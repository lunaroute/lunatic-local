//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell) inference engine for
//! **Qwen3-TTS-12Hz** (`0.6B`/`1.7B`, `Base` X-vector + `CustomVoice`).
//!
//! Mirrors the Apple Silicon Metal engine's precision: FP16 matrix weights (or Q8_0 for the
//! Talker + Code Predictor when `--quant q8_0`), FP32 activations / residual stream, FP32
//! RMSNorm/LayerNorm, FP16 KV caches, and the same streaming vocoder state semantics.
//! Weights are cached in the same backbone-neutral `.lunatic-tts-<quant>-v1.ttsc` sidecar as
//! Metal. Logits are sampled on the host with the shared [`model::qwen3_tts::sampling`] code so
//! seeded sampling matches the CPU FP32 oracle token-for-token given matching logits.

use anyhow::{ensure, Context as _, Result};
use half::f16;
use model::cohere_asr::quantize_q8_0_rows;
use model::qwen3_tts::config::{Qwen3TtsConfig, TtsModelType};
use model::qwen3_tts::prompt;
use model::qwen3_tts::sampling::{apply_talker_masks, sample_logits, TtsRng, TtsSampleParams};
use model::qwen3_tts::speaker::SpeakerEncoder;
use model::qwen3_tts::stream::{check_abort, StopReason, TtsTiming};
use model::qwen3_tts::vocoder::{DecoderBlock, VocoderDecoder};
use model::qwen3_tts::weights::{
    load_f32_1d, load_f32_2d, open_validated_roots, LinearF32, SnakeBetaParams,
};
use model::qwen3_tts::{expected_prefill_len, Qwen3TtsRequest, TtsQuant, MAX_TALKER_POS};
use model::qwen3_tts_audio::mel_spectrogram_24k;
use model::tts_cache::TtsCache;
use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use crate::params::TtsOpArgs;
use crate::runtime::{copy_dtod_async, Context, Device, DeviceBuffer, Event, Graph, GraphExec, Kernels, LaunchConfig, Stream};

const MAX_CP_POS: usize = 16;
const PREFILL_CHUNK: usize = 64;
const VOC_MAX_CHUNK: usize = 16;

// ===================== Buffer store =====================

struct Bufs {
    ctx: Context,
    keep: Vec<DeviceBuffer>,
}

impl Bufs {
    fn new(ctx: Context) -> Self {
        Self { ctx, keep: Vec::new() }
    }

    fn alloc_bytes(&mut self, bytes: usize) -> Result<usize> {
        let b = DeviceBuffer::alloc(&self.ctx, bytes.max(16).next_multiple_of(16))?;
        self.keep.push(b);
        Ok(self.keep.len() - 1)
    }

    fn zero_bytes(&mut self, bytes: usize) -> Result<usize> {
        let i = self.alloc_bytes(bytes)?;
        self.keep[i].zero()?;
        Ok(i)
    }

    fn zero_f32(&mut self, n: usize) -> Result<usize> {
        self.zero_bytes(n.max(1) * 4)
    }

    fn zero_f16(&mut self, n: usize) -> Result<usize> {
        self.zero_bytes(n.max(1) * 2)
    }

    fn zero_u32(&mut self, n: usize) -> Result<usize> {
        self.zero_bytes(n.max(1) * 4)
    }

    fn f32(&mut self, data: &[f32]) -> Result<usize> {
        let i = self.alloc_bytes(data.len().max(1) * 4)?;
        if !data.is_empty() {
            self.keep[i].write(0, bytemuck::cast_slice(data))?;
        }
        Ok(i)
    }

    fn f16_from_f32(&mut self, data: &[f32]) -> Result<usize> {
        let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let i = self.alloc_bytes(bits.len().max(1) * 2)?;
        if !bits.is_empty() {
            self.keep[i].write(0, bytemuck::cast_slice(&bits))?;
        }
        Ok(i)
    }

    fn ptr(&self, i: usize) -> u64 {
        self.keep[i].ptr()
    }

    fn write_bytes(&self, i: usize, off: usize, data: &[u8]) -> Result<()> {
        self.keep[i].write(off, data)
    }

    fn write_f32(&self, i: usize, off_elems: usize, data: &[f32]) -> Result<()> {
        self.keep[i].write(off_elems * 4, bytemuck::cast_slice(data))
    }

    fn read_f32(&self, i: usize, off_elems: usize, dst: &mut [f32]) -> Result<()> {
        self.keep[i].read(off_elems * 4, bytemuck::cast_slice_mut(dst))
    }

    fn write_u32(&self, i: usize, off_elems: usize, data: &[u32]) -> Result<()> {
        self.keep[i].write(off_elems * 4, bytemuck::cast_slice(data))
    }

    fn read_u32(&self, i: usize, off_elems: usize, dst: &mut [u32]) -> Result<()> {
        self.keep[i].read(off_elems * 4, bytemuck::cast_slice_mut(dst))
    }
}

// ===================== GPU weight representations =====================

#[derive(Clone)]
enum GpuWeight {
    F16 {
        w: usize,
        bias: usize,
        has_bias: bool,
        in_dim: usize,
        out_dim: usize,
    },
    Q8 {
        codes: usize,
        scales: usize,
        bias: usize,
        has_bias: bool,
        in_dim: usize,
        out_dim: usize,
    },
}

impl GpuWeight {
    fn dims(&self) -> (usize, usize) {
        match self {
            Self::F16 { in_dim, out_dim, .. } | Self::Q8 { in_dim, out_dim, .. } => (*in_dim, *out_dim),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_linear_cached(
        bufs: &mut Bufs,
        cache: &mut TtsCache,
        key: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        load_linear: impl FnOnce() -> Result<LinearF32>,
        load_bias: impl FnOnce() -> Result<Vec<f32>>,
        quant: TtsQuant,
    ) -> Result<Self> {
        let use_q8 = quant == TtsQuant::Q8_0 && in_dim.is_multiple_of(32);
        let bias = if has_bias {
            let b = load_bias()?;
            bufs.f32(&b)?
        } else {
            bufs.zero_f32(1)?
        };
        if use_q8 {
            let codes_len = out_dim * in_dim;
            let scales_len = out_dim * (in_dim / 32) * 2;
            if let Some((c, s)) = cache.get(key.as_bytes(), codes_len, scales_len) {
                let cb = bufs.alloc_bytes(codes_len)?;
                bufs.write_bytes(cb, 0, c)?;
                let sb = bufs.alloc_bytes(scales_len)?;
                bufs.write_bytes(sb, 0, s)?;
                return Ok(Self::Q8 { codes: cb, scales: sb, bias, has_bias, in_dim, out_dim });
            }
            let lin = load_linear()?;
            let (c_vec, s_vec) = quantize_q8_0_rows(&lin.weight, lin.out_dim, lin.in_dim);
            let s_bytes = bytemuck::cast_slice(&s_vec);
            cache.put(key.as_bytes(), &c_vec, s_bytes);
            let cb = bufs.alloc_bytes(codes_len)?;
            bufs.write_bytes(cb, 0, &c_vec)?;
            let sb = bufs.alloc_bytes(scales_len)?;
            bufs.write_bytes(sb, 0, s_bytes)?;
            Ok(Self::Q8 { codes: cb, scales: sb, bias, has_bias: lin.bias.is_some(), in_dim, out_dim })
        } else {
            let w_len = out_dim * in_dim * 2;
            if let Some((wb, _)) = cache.get(key.as_bytes(), w_len, 0) {
                let w = bufs.alloc_bytes(w_len)?;
                bufs.write_bytes(w, 0, wb)?;
                return Ok(Self::F16 { w, bias, has_bias, in_dim, out_dim });
            }
            let lin = load_linear()?;
            let bits: Vec<u16> = lin.weight.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let bytes = bytemuck::cast_slice(&bits);
            cache.put(key.as_bytes(), bytes, &[]);
            let w = bufs.alloc_bytes(w_len)?;
            bufs.write_bytes(w, 0, bytes)?;
            Ok(Self::F16 { w, bias, has_bias: lin.bias.is_some(), in_dim, out_dim })
        }
    }

    fn from_concat_cached(
        bufs: &mut Bufs,
        cache: &mut TtsCache,
        parts: &[(&str, usize, &dyn Fn() -> Result<LinearF32>)],
        in_dim: usize,
        quant: TtsQuant,
    ) -> Result<Self> {
        let total_out: usize = parts.iter().map(|(_, od, _)| *od).sum();
        let bias = bufs.zero_f32(1)?;
        let use_q8 = quant == TtsQuant::Q8_0 && in_dim.is_multiple_of(32);
        if use_q8 {
            let nb = in_dim / 32;
            let codes_total = total_out * in_dim;
            let scales_total = total_out * nb * 2;
            let cb = bufs.alloc_bytes(codes_total)?;
            let sb = bufs.alloc_bytes(scales_total)?;
            let mut row_off = 0usize;
            for (key, out_dim, loader) in parts {
                let c_len = out_dim * in_dim;
                let s_len = out_dim * nb * 2;
                let c_off = row_off * in_dim;
                let s_off = row_off * nb * 2;
                if let Some((c, s)) = cache.get(key.as_bytes(), c_len, s_len) {
                    bufs.write_bytes(cb, c_off, c)?;
                    bufs.write_bytes(sb, s_off, s)?;
                } else {
                    let lin = loader()?;
                    let (c_vec, s_vec) = quantize_q8_0_rows(&lin.weight, lin.out_dim, lin.in_dim);
                    let s_bytes = bytemuck::cast_slice(&s_vec);
                    cache.put(key.as_bytes(), &c_vec, s_bytes);
                    bufs.write_bytes(cb, c_off, &c_vec)?;
                    bufs.write_bytes(sb, s_off, s_bytes)?;
                }
                row_off += out_dim;
            }
            Ok(Self::Q8 { codes: cb, scales: sb, bias, has_bias: false, in_dim, out_dim: total_out })
        } else {
            let w_total = total_out * in_dim * 2;
            let wb = bufs.alloc_bytes(w_total)?;
            let mut row_off = 0usize;
            for (key, out_dim, loader) in parts {
                let w_len = out_dim * in_dim * 2;
                let w_off = row_off * in_dim * 2;
                if let Some((bytes, _)) = cache.get(key.as_bytes(), w_len, 0) {
                    bufs.write_bytes(wb, w_off, bytes)?;
                } else {
                    let lin = loader()?;
                    let bits: Vec<u16> = lin.weight.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    let bytes = bytemuck::cast_slice(&bits);
                    cache.put(key.as_bytes(), bytes, &[]);
                    bufs.write_bytes(wb, w_off, bytes)?;
                }
                row_off += out_dim;
            }
            Ok(Self::F16 { w: wb, bias, has_bias: false, in_dim, out_dim: total_out })
        }
    }

    fn from_concat_f16(bufs: &mut Bufs, parts: &[&LinearF32]) -> Result<Self> {
        let in_dim = parts[0].in_dim;
        let total_out: usize = parts.iter().map(|p| p.out_dim).sum();
        let mut merged = Vec::with_capacity(total_out * in_dim);
        for p in parts {
            merged.extend_from_slice(&p.weight);
        }
        let bias = bufs.zero_f32(1)?;
        let w = bufs.f16_from_f32(&merged)?;
        Ok(Self::F16 { w, bias, has_bias: false, in_dim, out_dim: total_out })
    }

    fn from_linear_f16(bufs: &mut Bufs, lin: &LinearF32) -> Result<Self> {
        let has_bias = lin.bias.is_some();
        let bias = match &lin.bias {
            Some(b) => bufs.f32(b)?,
            None => bufs.zero_f32(1)?,
        };
        let w = bufs.f16_from_f32(&lin.weight)?;
        Ok(Self::F16 { w, bias, has_bias, in_dim: lin.in_dim, out_dim: lin.out_dim })
    }
}

// ===================== GPU layer / vocoder weight bundles =====================

#[derive(Clone)]
struct CudaLayer {
    input_norm: usize,
    post_norm: usize,
    qkv_proj: GpuWeight,
    o_proj: GpuWeight,
    q_norm: Option<usize>,
    k_norm: Option<usize>,
    attn_scale: Option<usize>,
    gu_proj: GpuWeight,
    down_proj: GpuWeight,
    mlp_scale: Option<usize>,
    k_cache: usize,
    v_cache: usize,
}

#[derive(Clone)]
struct CudaCausalConv {
    w: usize,
    bias: usize,
    hist: usize,
    hist_tmp: usize,
    in_c: usize,
    out_c: usize,
    k: usize,
    dilation: usize,
    pad: usize,
    depthwise: bool,
}

#[derive(Clone)]
struct CudaConvT {
    w: usize,
    bias: usize,
    carry_in: Option<usize>,
    carry_out: Option<usize>,
    in_c: usize,
    out_c: usize,
    stride: usize,
}

#[derive(Clone)]
struct CudaSnake {
    exp_alpha: usize,
    inv_beta: usize,
    c: usize,
}

#[derive(Clone)]
struct CudaConvNext {
    dw: CudaCausalConv,
    ln_w: usize,
    ln_b: usize,
    pw1: GpuWeight,
    pw2: GpuWeight,
    gamma: usize,
    dim: usize,
}

#[derive(Clone)]
struct CudaResUnit {
    act1: CudaSnake,
    conv1: CudaCausalConv,
    act2: CudaSnake,
    conv2: CudaCausalConv,
    dim: usize,
}

#[derive(Clone)]
struct CudaDecoderBlock {
    snake: CudaSnake,
    up: CudaConvT,
    units: [CudaResUnit; 3],
    in_dim: usize,
}

// ===================== Host-side model state =====================

#[derive(Clone)]
struct TalkerPrefixKey {
    header_ids: [u32; 3],
    lang_id: Option<u32>,
    speaker: Option<Vec<f32>>,
}

impl TalkerPrefixKey {
    fn matches(&self, other: &Self) -> bool {
        if self.header_ids != other.header_ids || self.lang_id != other.lang_id {
            return false;
        }
        match (&self.speaker, &other.speaker) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            _ => false,
        }
    }
}

struct TScratch {
    nx: usize,
    qkv: usize,
    q: usize,
    ao: usize,
    o: usize,
    gu: usize,
    swi: usize,
    down: usize,
    logits: usize,
}

struct VocCuda {
    sem_cb: usize,
    ac_cbs: usize,
    w_sem: usize,
    b_sem: usize,
    w_ac: usize,
    b_ac: usize,
    pre_conv: CudaCausalConv,
    pt_in: GpuWeight,
    pt_layers: Vec<CudaLayer>,
    pt_norm: usize,
    pt_out: GpuWeight,
    pt_k_tmp: usize,
    pt_v_tmp: usize,
    up: [(CudaConvT, CudaConvNext); 2],
    init_conv: CudaCausalConv,
    blocks: [CudaDecoderBlock; 4],
    out_snake: CudaSnake,
    out_conv: CudaCausalConv,
    codes: usize,
    a: usize,
    b: usize,
    c: usize,
    pt_x: usize,
    pt_nx: usize,
    pt_qkv: usize,
    pt_q: usize,
    pt_ao: usize,
    pt_o: usize,
    pt_gu: usize,
    pt_swi: usize,
    pt_down: usize,
    max_chunk: usize,
}

struct LayerDims {
    n_q: usize,
    n_kv: usize,
    hd: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
}

struct TpCuda {
    fc1_w: usize,
    fc1_b: usize,
    fc2_w: usize,
    fc2_b: usize,
    fc1_out: usize,
    tp_in: usize,
    tp_mid: usize,
    tp_out: usize,
}

const TP_MAX_ROWS: usize = 512;

struct Runner<'a> {
    bufs: &'a Bufs,
    kernels: &'a Kernels,
    stream: &'a Stream,
}

impl Runner<'_> {
    fn launch(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut TtsOpArgs) -> Result<()> {
        let cfg = LaunchConfig::new(grid, block, self.stream);
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    /// Linear layer: `out = W · x` (m rows), with optional bias.
    fn gemm(&self, w: &GpuWeight, x: u64, out: u64, m: usize) -> Result<()> {
        let (in_dim, out_dim) = w.dims();
        match w {
            GpuWeight::F16 { w, bias, has_bias, .. } => {
                let bias_ptr = if *has_bias { self.bufs.ptr(*bias) } else { 0 };
                let mut a = TtsOpArgs {
                    b0: x,
                    b1: self.bufs.ptr(*w),
                    b2: bias_ptr,
                    b3: out,
                    a0: in_dim as u32,
                    a1: out_dim as u32,
                    a2: m as u32,
                    ..Default::default()
                };
                if m == 1 {
                    self.launch("tts_gemv_f16_warp_sk", [(out_dim as u32).div_ceil(4), 1, 1], [256, 1, 1], &mut a)
                } else if m == 2 {
                    self.launch("tts_gemv_f16_warp2", [(out_dim as u32).div_ceil(8), 1, 1], [256, 1, 1], &mut a)
                } else {
                    let qn = ((m + 7) / 8).clamp(1, 2);
                    let name = if qn == 1 { "tts_gemm_f16_tile32_q1" } else { "tts_gemm_f16_tile32_q2" };
                    let tile_m = (qn * 8) as u32;
                    self.launch(
                        name,
                        [(out_dim as u32).div_ceil(32), (m as u32).div_ceil(tile_m), 1],
                        [128, 1, 1],
                        &mut a,
                    )
                }
            }
            GpuWeight::Q8 { codes, scales, bias, has_bias, .. } => {
                let bias_ptr = if *has_bias { self.bufs.ptr(*bias) } else { 0 };
                let mut a = TtsOpArgs {
                    b0: x,
                    b1: self.bufs.ptr(*codes),
                    b2: self.bufs.ptr(*scales),
                    b3: bias_ptr,
                    b4: out,
                    a0: in_dim as u32,
                    a1: out_dim as u32,
                    a2: m as u32,
                    ..Default::default()
                };
                if m == 1 {
                    self.launch("tts_gemv_q8_0_warp_sk", [(out_dim as u32).div_ceil(4), 1, 1], [256, 1, 1], &mut a)
                } else if m == 2 {
                    self.launch("tts_gemv_q8_0_warp2", [(out_dim as u32).div_ceil(8), 1, 1], [256, 1, 1], &mut a)
                } else {
                    let qn = if m <= 8 { 1usize } else { 2usize };
                    let name = if qn == 1 { "tts_gemm_q8_0_tile32_q1" } else { "tts_gemm_q8_0_tile32_q2" };
                    let tile_m = (qn * 8) as u32;
                    self.launch(
                        name,
                        [(out_dim as u32).div_ceil(32), (m as u32).div_ceil(tile_m), 1],
                        [128, 1, 1],
                        &mut a,
                    )
                }
            }
        }
    }

    /// Vocoder-only Tensor-Core linear (`tts_gemm_hmma_f16`): stages f32 activations as f16.
    /// Only safe where activations stay within f16 range (vocoder features), not for Talker/CP
    /// intermediates (which can exceed f16 range / need f32 precision).
    fn gemm_hmma(&self, w: &GpuWeight, x: u64, out: u64, m: usize) -> Result<()> {
        let (in_dim, out_dim) = w.dims();
        if let GpuWeight::F16 { w, bias, has_bias, .. } = w {
            if m >= 2 && out_dim >= 32 && in_dim >= 32 {
                let bias_ptr = if *has_bias { self.bufs.ptr(*bias) } else { 0 };
                let mut a = TtsOpArgs {
                    b0: x,
                    b1: self.bufs.ptr(*w),
                    b2: bias_ptr,
                    b3: out,
                    a0: in_dim as u32,
                    a1: out_dim as u32,
                    a2: m as u32,
                    ..Default::default()
                };
                return self.launch(
                    "tts_gemm_hmma_f16",
                    [(out_dim as u32).div_ceil(64), (m as u32).div_ceil(32), 1],
                    [128, 1, 1],
                    &mut a,
                );
            }
        }
        self.gemm(w, x, out, m)
    }

    fn rmsnorm(&self, x: u64, w: u64, out: u64, rows: usize, dim: usize, eps: f32) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x,
            b1: w,
            b2: out,
            a0: dim as u32,
            a1: rows as u32,
            f0: eps,
            ..Default::default()
        };
        let blk = if dim >= 512 { 256u32 } else { 128u32 };
        self.launch("tts_rmsnorm", [rows as u32, 1, 1], [blk, 1, 1], &mut a)
    }

    fn add_rmsnorm(&self, x: u64, add: u64, w: u64, out: u64, rows: usize, dim: usize, eps: f32) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x,
            b1: add,
            b2: w,
            b3: out,
            a0: dim as u32,
            a1: rows as u32,
            f0: eps,
            ..Default::default()
        };
        let blk = if dim >= 512 { 256u32 } else { 128u32 };
        self.launch("tts_add_rmsnorm", [rows as u32, 1, 1], [blk, 1, 1], &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn qkv_rope(
        &self,
        qkv: u64,
        q_out: u64,
        q_norm: u64,
        k_norm: u64,
        k_cache: u64,
        v_cache: u64,
        n_q: usize,
        n_kv: usize,
        hd: usize,
        seq_len: usize,
        apply_qk_norm: bool,
        max_pos: usize,
        eps: f32,
        rope_theta: f32,
        pos_base: usize,
        slot_base: usize,
        pos_dev: u64,
    ) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: qkv,
            b1: q_out,
            b2: q_norm,
            b3: k_norm,
            b4: k_cache,
            b5: v_cache,
            b6: pos_dev,
            a0: n_q as u32,
            a1: n_kv as u32,
            a2: hd as u32,
            a3: seq_len as u32,
            a4: u32::from(apply_qk_norm),
            a5: max_pos as u32,
            a6: pos_base as u32,
            a7: slot_base as u32,
            f0: eps,
            f1: rope_theta,
            ..Default::default()
        };
        self.launch(
            "tts_qkv_rope",
            [seq_len as u32, (n_q + n_kv) as u32, 1],
            [32, 1, 1],
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        n_q: usize,
        n_kv: usize,
        hd: usize,
        seq_len: usize,
        window: u32,
        hist_base: usize,
        scale: f32,
        hist_dev: u64,
    ) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: q,
            b1: k_cache,
            b2: v_cache,
            b3: out,
            b4: hist_dev,
            a0: n_q as u32,
            a1: n_kv as u32,
            a2: hd as u32,
            a3: seq_len as u32,
            a4: window,
            a5: hist_base as u32,
            f0: scale,
            ..Default::default()
        };
        self.launch("tts_attn", [seq_len as u32, n_q as u32, 1], [256, 1, 1], &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_attn(
        &self,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        n_q: usize,
        n_kv: usize,
        hd: usize,
        seq_len: usize,
        apply_qk_norm: bool,
        max_pos: usize,
        eps: f32,
        rope_theta: f32,
        pos_base: usize,
        slot_base: usize,
        pos_dev: u64,
        rope_tab: u64,
        window: u32,
        scale: f32,
    ) -> Result<()> {
        let (qn, kn) = if apply_qk_norm { (q_norm, k_norm) } else { (0, 0) };
        let mut a = TtsOpArgs {
            b0: qkv,
            b1: qn,
            b2: kn,
            b3: k_cache,
            b4: v_cache,
            b5: out,
            b6: pos_dev,
            b7: rope_tab,
            a0: n_q as u32,
            a1: n_kv as u32,
            a2: hd as u32,
            a3: seq_len as u32,
            a4: window,
            a5: max_pos as u32,
            a6: pos_base as u32,
            a7: slot_base as u32,
            f0: eps,
            f1: rope_theta,
            f2: scale,
            ..Default::default()
        };
        self.launch("tts_rope_attn", [seq_len as u32, n_q as u32, 1], [256, 1, 1], &mut a)
    }

    /// Fused SwiGLU + down_proj GEMV for M=1 decode when `down_proj` is F16/Q8 and K <= 6144.
    fn gemm_down_gu(&self, w: &GpuWeight, gu: u64, out: u64) -> Result<()> {
        let (in_dim, out_dim) = w.dims();
        match w {
            GpuWeight::F16 { w, bias, has_bias, .. } => {
                let bias_ptr = if *has_bias { self.bufs.ptr(*bias) } else { 0 };
                let mut a = TtsOpArgs {
                    b0: gu,
                    b1: self.bufs.ptr(*w),
                    b2: bias_ptr,
                    b3: out,
                    a0: in_dim as u32,
                    a1: out_dim as u32,
                    ..Default::default()
                };
                self.launch(
                    "tts_gemv_down_gu_f16_warp",
                    [(out_dim as u32).div_ceil(8), 1, 1],
                    [256, 1, 1],
                    &mut a,
                )
            }
            GpuWeight::Q8 { codes, scales, bias, has_bias, .. } => {
                let bias_ptr = if *has_bias { self.bufs.ptr(*bias) } else { 0 };
                let mut a = TtsOpArgs {
                    b0: gu,
                    b1: self.bufs.ptr(*codes),
                    b2: self.bufs.ptr(*scales),
                    b3: bias_ptr,
                    b4: out,
                    a0: in_dim as u32,
                    a1: out_dim as u32,
                    ..Default::default()
                };
                self.launch(
                    "tts_gemv_down_gu_q8_0_warp",
                    [(out_dim as u32).div_ceil(8), 1, 1],
                    [256, 1, 1],
                    &mut a,
                )
            }
        }
    }

    fn swiglu(&self, gu: u64, out: u64, inter: usize, seq: usize) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: gu,
            b1: out,
            a0: inter as u32,
            a1: seq as u32,
            ..Default::default()
        };
        let g = ((seq * inter) as u32).div_ceil(256).max(1);
        self.launch("tts_swiglu", [g, 1, 1], [256, 1, 1], &mut a)
    }

    fn res_add(&self, x: u64, y: u64, scale: u64, count: usize, dim: usize) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x,
            b1: y,
            b2: scale,
            a0: count as u32,
            a1: dim as u32,
            ..Default::default()
        };
        let g = (count as u32).div_ceil(256).max(1);
        self.launch("tts_res_add", [g, 1, 1], [256, 1, 1], &mut a)
    }

    fn layernorm(&self, x: u64, w: u64, b: u64, out: u64, rows: usize, dim: usize, eps: f32) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x,
            b1: w,
            b2: b,
            b3: out,
            a0: dim as u32,
            a1: rows as u32,
            f0: eps,
            ..Default::default()
        };
        self.launch("tts_layernorm", [rows as u32, 1, 1], [128, 1, 1], &mut a)
    }

    fn gelu(&self, x: u64, count: usize) -> Result<()> {
        let mut a = TtsOpArgs { b0: x, a0: count as u32, ..Default::default() };
        let g = (count as u32).div_ceil(256).max(1);
        self.launch("tts_gelu", [g, 1, 1], [256, 1, 1], &mut a)
    }

    fn snake(&self, x: u64, exp_alpha: u64, inv_beta: u64, out: u64, c: usize, t_len: usize) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x,
            b1: exp_alpha,
            b2: inv_beta,
            b3: out,
            a0: c as u32,
            a1: t_len as u32,
            ..Default::default()
        };
        let g = ((c * t_len) as u32).div_ceil(256).max(1);
        self.launch("tts_snake", [g, 1, 1], [256, 1, 1], &mut a)
    }

    fn clamp(&self, x: u64, count: usize) -> Result<()> {
        let mut a = TtsOpArgs { b0: x, a0: count as u32, ..Default::default() };
        let g = (count as u32).div_ceil(256).max(1);
        self.launch("tts_clamp", [g, 1, 1], [256, 1, 1], &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    fn cp_gather_embed(
        &self,
        emb: u64,
        codes: u64,
        dst: u64,
        th: usize,
        table: usize,
        cp_vocab: usize,
        code_slot: usize,
    ) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: emb,
            b1: codes,
            b2: dst,
            a0: th as u32,
            a1: table as u32,
            a2: cp_vocab as u32,
            a3: code_slot as u32,
            ..Default::default()
        };
        self.launch(
            "tts_cp_gather_embed",
            [(th as u32).div_ceil(256).max(1), 1, 1],
            [256, 1, 1],
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn next_embed(
        &self,
        tts_pad: u64,
        codec_emb: u64,
        cp_emb: u64,
        codes: u64,
        out: u64,
        h: usize,
        n_res: usize,
        cp_vocab: usize,
    ) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: tts_pad,
            b1: codec_emb,
            b2: cp_emb,
            b3: codes,
            b4: out,
            a0: h as u32,
            a1: n_res as u32,
            a2: cp_vocab as u32,
            ..Default::default()
        };
        self.launch(
            "tts_next_embed",
            [(h as u32).div_ceil(256).max(1), 1, 1],
            [256, 1, 1],
            &mut a,
        )
    }

    fn sample(&self, logits: u64, codes: u64, rng: u64, cfg: u64, rng_slot: usize, out_slot: usize) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: logits,
            b1: codes,
            b2: rng,
            b3: cfg,
            a0: rng_slot as u32,
            a1: out_slot as u32,
            ..Default::default()
        };
        self.launch("tts_sample", [1, 1, 1], [256, 1, 1], &mut a)
    }

    fn causal_conv(&self, c: &CudaCausalConv, x: usize, out: usize, t_len: usize) -> Result<()> {
        if c.depthwise {
            let mut a = TtsOpArgs {
                b0: self.bufs.ptr(c.hist),
                b1: self.bufs.ptr(x),
                b2: self.bufs.ptr(c.w),
                b3: self.bufs.ptr(c.bias),
                b4: self.bufs.ptr(out),
                a0: c.in_c as u32,
                a1: c.k as u32,
                a2: t_len as u32,
                a3: c.pad as u32,
                ..Default::default()
            };
            let g = ((t_len * c.in_c) as u32).div_ceil(256).max(1);
            self.launch("tts_causal_conv_dw", [g, 1, 1], [256, 1, 1], &mut a)?;
        } else if c.k == 1 && c.pad == 0 {
            // 1x1 conv is a plain F16 linear layer (weights are already [out_c, 1, in_c]).
            let w = GpuWeight::F16 {
                w: c.w,
                bias: c.bias,
                has_bias: true,
                in_dim: c.in_c,
                out_dim: c.out_c,
            };
            self.gemm_hmma(&w, self.bufs.ptr(x), self.bufs.ptr(out), t_len)?;
        } else {
            let mut a = TtsOpArgs {
                b0: self.bufs.ptr(c.hist),
                b1: self.bufs.ptr(x),
                b2: self.bufs.ptr(c.w),
                b3: self.bufs.ptr(c.bias),
                b4: self.bufs.ptr(out),
                a0: c.in_c as u32,
                a1: c.out_c as u32,
                a2: c.k as u32,
                a3: c.dilation as u32,
                a4: t_len as u32,
                a5: c.pad as u32,
                ..Default::default()
            };
            if c.out_c >= 32 && c.in_c >= 32 && t_len >= 8 {
                self.launch(
                    "tts_conv_hmma_f16",
                    [(c.out_c as u32).div_ceil(64), (t_len as u32).div_ceil(32), 1],
                    [128, 1, 1],
                    &mut a,
                )?;
            } else if t_len >= 256 {
                self.launch(
                    "tts_causal_conv_tile32",
                    [(t_len as u32).div_ceil(32), (c.out_c as u32).div_ceil(32), 1],
                    [128, 1, 1],
                    &mut a,
                )?;
            } else {
                self.launch(
                    "tts_causal_conv4",
                    [(t_len as u32).div_ceil(4), c.out_c as u32, 1],
                    [128, 1, 1],
                    &mut a,
                )?;
            }
        }
        if c.pad > 0 {
            let elems = c.pad * c.in_c;
            let mut a = TtsOpArgs {
                b0: self.bufs.ptr(c.hist),
                b1: self.bufs.ptr(x),
                b2: self.bufs.ptr(c.hist_tmp),
                a0: c.in_c as u32,
                a1: t_len as u32,
                a2: c.pad as u32,
                ..Default::default()
            };
            let g = (elems as u32).div_ceil(256).max(1);
            self.launch("tts_conv_history", [g, 1, 1], [256, 1, 1], &mut a)?;
            copy_dtod_async(
                self.bufs.ptr(c.hist),
                self.bufs.ptr(c.hist_tmp),
                elems * 4,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn conv_t_stateless(&self, up: &CudaConvT, x: usize, out: usize, t_len: usize) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: self.bufs.ptr(x),
            b1: self.bufs.ptr(up.w),
            b2: self.bufs.ptr(up.bias),
            b3: self.bufs.ptr(out),
            a0: up.in_c as u32,
            a1: up.out_c as u32,
            a2: up.stride as u32,
            a3: t_len as u32,
            ..Default::default()
        };
        self.launch(
            "tts_conv_t_stateless",
            [(t_len * up.stride) as u32, up.out_c as u32, 1],
            [128, 1, 1],
            &mut a,
        )
    }

    fn conv_t_oa(&self, up: &CudaConvT, x: usize, out: usize, t_len: usize) -> Result<()> {
        let carry_in = up.carry_in.expect("oa carry_in");
        let carry_out = up.carry_out.expect("oa carry_out");
        let mut a = TtsOpArgs {
            b0: self.bufs.ptr(x),
            b1: self.bufs.ptr(up.w),
            b2: self.bufs.ptr(up.bias),
            b3: self.bufs.ptr(carry_in),
            b4: self.bufs.ptr(out),
            b5: self.bufs.ptr(carry_out),
            a0: up.in_c as u32,
            a1: up.out_c as u32,
            a2: up.stride as u32,
            a3: t_len as u32,
            ..Default::default()
        };
        if up.in_c >= 32 && up.out_c >= 32 && t_len >= 8 && (up.in_c % 8) == 0 {
            self.launch(
                "tts_conv_t_oa_hmma_f16",
                [
                    (up.out_c as u32).div_ceil(64),
                    ((t_len + 1) as u32).div_ceil(32),
                    up.stride as u32,
                ],
                [128, 1, 1],
                &mut a,
            )?;
        } else {
            self.launch(
                "tts_conv_t_oa_tile32",
                [
                    ((t_len + 1) as u32).div_ceil(32),
                    (up.out_c as u32).div_ceil(32),
                    up.stride as u32,
                ],
                [128, 1, 1],
                &mut a,
            )?;
        }
        copy_dtod_async(
            self.bufs.ptr(carry_in),
            self.bufs.ptr(carry_out),
            up.stride * up.out_c * 4,
            self.stream,
        )
    }

    /// Shared Qwen3-style transformer stack (Talker, Code Predictor). Writes the final
    /// RMSNorm-weighted hidden rows into `sc.nx` and (when `head` is given) the last-row logits
    /// into `sc.logits`.
    #[allow(clippy::too_many_arguments)]
    fn transformer_forward(
        &self,
        layers: &[CudaLayer],
        final_norm: usize,
        head: Option<&GpuWeight>,
        x: usize,
        seq_len: usize,
        hidden: usize,
        dims: &LayerDims,
        max_pos: usize,
        pos_base: usize,
        slot_base: usize,
        window: u32,
        apply_qk_norm: bool,
        pos_dev: u64,
        hist_dev: u64,
        rope_tab: u64,
        sc: &TScratch,
    ) -> Result<()> {
        let scale = 1.0f32 / (dims.hd as f32).sqrt();
        self.rmsnorm(
            self.bufs.ptr(x),
            self.bufs.ptr(layers[0].input_norm),
            self.bufs.ptr(sc.nx),
            seq_len,
            hidden,
            dims.eps,
        )?;
        for (li, l) in layers.iter().enumerate() {
            self.gemm(&l.qkv_proj, self.bufs.ptr(sc.nx), self.bufs.ptr(sc.qkv), seq_len)?;
            let qn = l.q_norm.map(|i| self.bufs.ptr(i)).unwrap_or(0);
            let kn = l.k_norm.map(|i| self.bufs.ptr(i)).unwrap_or(0);
            if seq_len == 1 {
                self.rope_attn(
                    self.bufs.ptr(sc.qkv),
                    qn,
                    kn,
                    self.bufs.ptr(l.k_cache),
                    self.bufs.ptr(l.v_cache),
                    self.bufs.ptr(sc.ao),
                    dims.n_q,
                    dims.n_kv,
                    dims.hd,
                    seq_len,
                    apply_qk_norm,
                    max_pos,
                    dims.eps,
                    dims.rope_theta,
                    pos_base,
                    slot_base,
                    pos_dev,
                    rope_tab,
                    window,
                    scale,
                )?;
            } else {
                self.qkv_rope(
                    self.bufs.ptr(sc.qkv),
                    self.bufs.ptr(sc.q),
                    qn,
                    kn,
                    self.bufs.ptr(l.k_cache),
                    self.bufs.ptr(l.v_cache),
                    dims.n_q,
                    dims.n_kv,
                    dims.hd,
                    seq_len,
                    apply_qk_norm,
                    max_pos,
                    dims.eps,
                    dims.rope_theta,
                    pos_base,
                    slot_base,
                    pos_dev,
                )?;
                self.attn(
                    self.bufs.ptr(sc.q),
                    self.bufs.ptr(l.k_cache),
                    self.bufs.ptr(l.v_cache),
                    self.bufs.ptr(sc.ao),
                    dims.n_q,
                    dims.n_kv,
                    dims.hd,
                    seq_len,
                    window,
                    slot_base,
                    scale,
                    hist_dev,
                )?;
            }
            self.gemm(&l.o_proj, self.bufs.ptr(sc.ao), self.bufs.ptr(sc.o), seq_len)?;
            self.add_rmsnorm(
                self.bufs.ptr(x),
                self.bufs.ptr(sc.o),
                self.bufs.ptr(l.post_norm),
                self.bufs.ptr(sc.nx),
                seq_len,
                hidden,
                dims.eps,
            )?;
            self.gemm(&l.gu_proj, self.bufs.ptr(sc.nx), self.bufs.ptr(sc.gu), seq_len)?;
            if seq_len == 1 && dims.inter <= 6144 {
                self.gemm_down_gu(&l.down_proj, self.bufs.ptr(sc.gu), self.bufs.ptr(sc.down))?;
            } else {
                self.swiglu(self.bufs.ptr(sc.gu), self.bufs.ptr(sc.swi), dims.inter, seq_len)?;
                self.gemm(&l.down_proj, self.bufs.ptr(sc.swi), self.bufs.ptr(sc.down), seq_len)?;
            }
            let next_norm = if li + 1 < layers.len() { layers[li + 1].input_norm } else { final_norm };
            self.add_rmsnorm(
                self.bufs.ptr(x),
                self.bufs.ptr(sc.down),
                self.bufs.ptr(next_norm),
                self.bufs.ptr(sc.nx),
                seq_len,
                hidden,
                dims.eps,
            )?;
        }
        if let Some(h) = head {
            let last_row = (seq_len - 1) * hidden;
            let x_ptr = self.bufs.ptr(sc.nx) + (last_row * 4) as u64;
            self.gemm(h, x_ptr, self.bufs.ptr(sc.logits), 1)?;
        }
        Ok(())
    }
}

impl Qwen3TtsCuda {
    fn runner(&self) -> Runner<'_> {
        Runner { bufs: &self.bufs, kernels: &self.kernels, stream: &self.stream }
    }
}

// ===================== Engine =====================

/// Complete native CUDA execution engine for Qwen3-TTS-12Hz.
pub struct Qwen3TtsCuda {
    cfg: Qwen3TtsConfig,
    quant: TtsQuant,
    bufs: Bufs,
    kernels: Kernels,
    stream: Stream,
    device_name: String,
    pub gpu_mem_bytes: u64,

    speaker_encoder: Option<SpeakerEncoder>,
    text_embedding: Vec<f32>,
    codec_embedding: Vec<f32>,
    tts_bos: Vec<f32>,
    tts_eos: Vec<f32>,
    tts_pad: Vec<f32>,
    tp: TpCuda,
    prefix_cache: RefCell<Option<(TalkerPrefixKey, usize)>>,

    talker_layers: Vec<CudaLayer>,
    t_final_norm: usize,
    t_codec_head: GpuWeight,
    t_x: usize,
    t_scratch: TScratch,
    t_pos: usize,
    tts_pad_gpu: usize,
    codec_emb_gpu: usize,
    talker_graph: Option<GraphExec>,
    t_rope_tab: usize,
    cp_rope_tab: usize,

    cp_small_to_mtp: Option<GpuWeight>,
    cp_layers: Vec<CudaLayer>,
    cp_final_norm: usize,
    cp_lm_heads: Vec<GpuWeight>,
    cp_emb_gpu: usize,
    cp_in: usize,
    cp_x: usize,
    cp_scratch: TScratch,
    cp_codes_gpu: usize,
    cp_rng_gpu: usize,
    cp_cfg_gpu: usize,
    cp_cfg_cached: RefCell<Option<[u32; 5]>>,
    cp_graph: Option<GraphExec>,

    voc: VocCuda,
    voc_abs_pos: usize,
    voc_hist_len: usize,
    voc_dirty: bool,
}

impl Qwen3TtsCuda {
    /// Load Qwen3-TTS-12Hz onto an NVIDIA CUDA GPU (`device_ordinal` or `LUNATIC_CUDA_DEVICE`, else 0).
    pub fn load(dir: &Path, quant: TtsQuant, device_ordinal: Option<usize>) -> Result<Self> {
        let ord = device_ordinal
            .or_else(|| std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()))
            .unwrap_or(0);
        let dev = Device::get(ord).with_context(|| format!("open CUDA device {ord} for TTS"))?;
        let device_name = dev.name().unwrap_or_else(|_| format!("CUDA {ord}"));
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let stream = Stream::new(&ctx, 0)?;
        let mut bufs = Bufs::new(ctx.clone());

        let cfg = Qwen3TtsConfig::from_dir(dir)?;
        let (root_st, tok_st) = open_validated_roots(dir)?;
        let cache_variant = format!("{}-v1", quant.as_str());
        let mut cache = TtsCache::open(dir, &root_st, &tok_st, &cache_variant);

        let speaker_encoder = match (&cfg.speaker_encoder, cfg.model_type) {
            (Some(se_cfg), TtsModelType::Base) => Some(SpeakerEncoder::load(&root_st, se_cfg)?),
            _ => None,
        };

        let tc = cfg.talker.clone();
        let h = tc.hidden_size;
        let th = tc.text_hidden_size;
        let inter = tc.intermediate_size;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let hd = tc.head_dim;

        let text_embedding = load_f32_2d(&root_st, "talker.model.text_embedding.weight", tc.text_vocab_size, th)?;
        let codec_embedding = load_f32_2d(&root_st, "talker.model.codec_embedding.weight", tc.vocab_size, h)?;
        let text_fc1 = LinearF32::load(&root_st, "talker.text_projection.linear_fc1", th, th, true)?;
        let text_fc2 = LinearF32::load(&root_st, "talker.text_projection.linear_fc2", th, h, true)?;
        // Precompute the three special-token projections on CPU (3 rows only), then upload the
        // FP32 text projection MLP for GPU-side prompt assembly.
        let specials = prompt::project_text_ids(
            &[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id],
            &text_embedding,
            th,
            &text_fc1,
            &text_fc2,
        );
        let tts_bos = specials[0..h].to_vec();
        let tts_eos = specials[h..2 * h].to_vec();
        let tts_pad = specials[2 * h..3 * h].to_vec();
        let tp_fc1_out = text_fc1.out_dim;
        let zero_fc1_b = vec![0.0f32; tp_fc1_out];
        let zero_fc2_b = vec![0.0f32; h];
        let tp = TpCuda {
            fc1_w: bufs.f32(&text_fc1.weight)?,
            fc1_b: bufs.f32(text_fc1.bias.as_deref().unwrap_or(&zero_fc1_b))?,
            fc2_w: bufs.f32(&text_fc2.weight)?,
            fc2_b: bufs.f32(text_fc2.bias.as_deref().unwrap_or(&zero_fc2_b))?,
            fc1_out: tp_fc1_out,
            tp_in: bufs.zero_f32(TP_MAX_ROWS * th)?,
            tp_mid: bufs.zero_f32(TP_MAX_ROWS * tp_fc1_out)?,
            tp_out: bufs.zero_f32(TP_MAX_ROWS * h)?,
        };
        drop(text_fc1);
        drop(text_fc2);

        // Talker layers
        let mut talker_layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = format!("talker.model.layers.{i}");
            let load_lin = |suffix: &str, id: usize, od: usize| {
                LinearF32::load(&root_st, &format!("{p}.self_attn.{suffix}"), id, od, false)
            };
            let load_mlp = |suffix: &str, id: usize, od: usize| {
                LinearF32::load(&root_st, &format!("{p}.mlp.{suffix}"), id, od, false)
            };
            let no_bias = || Ok(Vec::new());
            let qk = format!("{p}.q");
            let kk = format!("{p}.k");
            let vk = format!("{p}.v");
            let gk = format!("{p}.gate");
            let uk = format!("{p}.up");
            let qkv_proj = GpuWeight::from_concat_cached(
                &mut bufs,
                &mut cache,
                &[
                    (&qk, q_dim, &|| load_lin("q_proj", h, q_dim)),
                    (&kk, kv_dim, &|| load_lin("k_proj", h, kv_dim)),
                    (&vk, kv_dim, &|| load_lin("v_proj", h, kv_dim)),
                ],
                h,
                quant,
            )?;
            let gu_proj = GpuWeight::from_concat_cached(
                &mut bufs,
                &mut cache,
                &[
                    (&gk, inter, &|| load_mlp("gate_proj", h, inter)),
                    (&uk, inter, &|| load_mlp("up_proj", h, inter)),
                ],
                h,
                quant,
            )?;
            talker_layers.push(CudaLayer {
                input_norm: bufs.f32(&load_f32_1d(&root_st, &format!("{p}.input_layernorm.weight"), h)?)?,
                post_norm: bufs.f32(&load_f32_1d(&root_st, &format!("{p}.post_attention_layernorm.weight"), h)?)?,
                qkv_proj,
                o_proj: GpuWeight::from_linear_cached(
                    &mut bufs,
                    &mut cache,
                    &format!("{p}.o"),
                    q_dim,
                    h,
                    false,
                    || load_lin("o_proj", q_dim, h),
                    no_bias,
                    quant,
                )?,
                q_norm: Some(bufs.f32(&load_f32_1d(&root_st, &format!("{p}.self_attn.q_norm.weight"), hd)?)?),
                k_norm: Some(bufs.f32(&load_f32_1d(&root_st, &format!("{p}.self_attn.k_norm.weight"), hd)?)?),
                attn_scale: None,
                gu_proj,
                down_proj: GpuWeight::from_linear_cached(
                    &mut bufs,
                    &mut cache,
                    &format!("{p}.down"),
                    inter,
                    h,
                    false,
                    || load_mlp("down_proj", inter, h),
                    no_bias,
                    quant,
                )?,
                mlp_scale: None,
                k_cache: bufs.zero_f16(MAX_TALKER_POS * kv_dim)?,
                v_cache: bufs.zero_f16(MAX_TALKER_POS * kv_dim)?,
            });
        }
        let t_final_norm = bufs.f32(&load_f32_1d(&root_st, "talker.model.norm.weight", h)?)?;
        let t_codec_head = GpuWeight::from_linear_cached(
            &mut bufs,
            &mut cache,
            "talker.codec_head",
            h,
            tc.vocab_size,
            false,
            || LinearF32::load(&root_st, "talker.codec_head", h, tc.vocab_size, false),
            || Ok(Vec::new()),
            quant,
        )?;

        // Code Predictor
        let cpc = tc.code_predictor_config.clone();
        let ch = cpc.hidden_size;
        let c_inter = cpc.intermediate_size;
        let cq_dim = cpc.num_attention_heads * cpc.head_dim;
        let ckv_dim = cpc.num_key_value_heads * cpc.head_dim;
        let n_res = cpc.num_code_groups - 1;
        let cp_small_to_mtp = if ch != h {
            Some(GpuWeight::from_linear_cached(
                &mut bufs,
                &mut cache,
                "cp.small_to_mtp",
                h,
                ch,
                true,
                || LinearF32::load(&root_st, "talker.code_predictor.small_to_mtp_projection", h, ch, true),
                || load_f32_1d(&root_st, "talker.code_predictor.small_to_mtp_projection.bias", ch),
                quant,
            )?)
        } else {
            None
        };
        let mut cp_emb_packed = Vec::with_capacity(n_res * cpc.vocab_size * h);
        for i in 0..n_res {
            cp_emb_packed.extend_from_slice(&load_f32_2d(
                &root_st,
                &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                cpc.vocab_size,
                h,
            )?);
        }
        let cp_emb_gpu = bufs.f32(&cp_emb_packed)?;
        drop(cp_emb_packed);
        let mut cp_layers = Vec::with_capacity(cpc.num_hidden_layers);
        for i in 0..cpc.num_hidden_layers {
            let p = format!("talker.code_predictor.model.layers.{i}");
            let load_lin = |suffix: &str, id: usize, od: usize| {
                LinearF32::load(&root_st, &format!("{p}.self_attn.{suffix}"), id, od, false)
            };
            let load_mlp = |suffix: &str, id: usize, od: usize| {
                LinearF32::load(&root_st, &format!("{p}.mlp.{suffix}"), id, od, false)
            };
            let no_bias = || Ok(Vec::new());
            let qk = format!("cp.{i}.q");
            let kk = format!("cp.{i}.k");
            let vk = format!("cp.{i}.v");
            let gk = format!("cp.{i}.gate");
            let uk = format!("cp.{i}.up");
            let qkv_proj = GpuWeight::from_concat_cached(
                &mut bufs,
                &mut cache,
                &[
                    (&qk, cq_dim, &|| load_lin("q_proj", ch, cq_dim)),
                    (&kk, ckv_dim, &|| load_lin("k_proj", ch, ckv_dim)),
                    (&vk, ckv_dim, &|| load_lin("v_proj", ch, ckv_dim)),
                ],
                ch,
                quant,
            )?;
            let gu_proj = GpuWeight::from_concat_cached(
                &mut bufs,
                &mut cache,
                &[
                    (&gk, c_inter, &|| load_mlp("gate_proj", ch, c_inter)),
                    (&uk, c_inter, &|| load_mlp("up_proj", ch, c_inter)),
                ],
                ch,
                quant,
            )?;
            cp_layers.push(CudaLayer {
                input_norm: bufs.f32(&load_f32_1d(&root_st, &format!("{p}.input_layernorm.weight"), ch)?)?,
                post_norm: bufs.f32(&load_f32_1d(&root_st, &format!("{p}.post_attention_layernorm.weight"), ch)?)?,
                qkv_proj,
                o_proj: GpuWeight::from_linear_cached(
                    &mut bufs,
                    &mut cache,
                    &format!("cp.{i}.o"),
                    cq_dim,
                    ch,
                    false,
                    || load_lin("o_proj", cq_dim, ch),
                    no_bias,
                    quant,
                )?,
                q_norm: Some(bufs.f32(&load_f32_1d(&root_st, &format!("{p}.self_attn.q_norm.weight"), cpc.head_dim)?)?),
                k_norm: Some(bufs.f32(&load_f32_1d(&root_st, &format!("{p}.self_attn.k_norm.weight"), cpc.head_dim)?)?),
                attn_scale: None,
                gu_proj,
                down_proj: GpuWeight::from_linear_cached(
                    &mut bufs,
                    &mut cache,
                    &format!("cp.{i}.down"),
                    c_inter,
                    ch,
                    false,
                    || load_mlp("down_proj", c_inter, ch),
                    no_bias,
                    quant,
                )?,
                mlp_scale: None,
                k_cache: bufs.zero_f16(MAX_CP_POS * ckv_dim)?,
                v_cache: bufs.zero_f16(MAX_CP_POS * ckv_dim)?,
            });
        }
        let cp_final_norm = bufs.f32(&load_f32_1d(&root_st, "talker.code_predictor.model.norm.weight", ch)?)?;
        let mut cp_lm_heads = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let head_name = format!("talker.code_predictor.lm_head.{i}");
            cp_lm_heads.push(GpuWeight::from_linear_cached(
                &mut bufs,
                &mut cache,
                &format!("cp.lm_head.{i}"),
                ch,
                cpc.vocab_size,
                false,
                || LinearF32::load(&root_st, &head_name, ch, cpc.vocab_size, false),
                || Ok(Vec::new()),
                quant,
            )?);
        }
        cache.finish();

        // Vocoder (F16 linear / conv weights, F32 norms, biases, codebooks)
        let voc_cpu = VocoderDecoder::load(&tok_st, &cfg.vocoder)?;
        let vc = cfg.vocoder.clone();
        let voc_max_chunk = VOC_MAX_CHUNK;
        let sem_cb = bufs.f16_from_f32(&voc_cpu.rvq.semantic_codebook)?;
        let mut ac_all = Vec::new();
        for cb in &voc_cpu.rvq.acoustic_codebooks {
            ac_all.extend_from_slice(cb);
        }
        let ac_cbs = bufs.f16_from_f32(&ac_all)?;
        let od = voc_cpu.rvq.out_dim;
        let zero_bias = vec![0.0f32; od];
        let w_sem = bufs.f16_from_f32(&voc_cpu.rvq.semantic_out_proj.weight)?;
        let b_sem = bufs.f32(voc_cpu.rvq.semantic_out_proj.bias.as_deref().unwrap_or(&zero_bias))?;
        let w_ac = bufs.f16_from_f32(&voc_cpu.rvq.acoustic_out_proj.weight)?;
        let b_ac = bufs.f32(voc_cpu.rvq.acoustic_out_proj.bias.as_deref().unwrap_or(&zero_bias))?;
        let voc_pre_conv = upload_conv(&mut bufs, &voc_cpu.pre_conv.w, false)?;
        let voc_pt_in = GpuWeight::from_linear_f16(&mut bufs, &voc_cpu.pt_in_proj)?;
        let pt_slot_cap = vc.sliding_window + voc_max_chunk;
        let mut voc_pt_layers = Vec::with_capacity(vc.num_hidden_layers);
        for l in &voc_cpu.pt_layers {
            voc_pt_layers.push(CudaLayer {
                input_norm: bufs.f32(&l.input_norm)?,
                post_norm: bufs.f32(&l.post_norm)?,
                qkv_proj: GpuWeight::from_concat_f16(&mut bufs, &[&l.q_proj, &l.k_proj, &l.v_proj])?,
                o_proj: GpuWeight::from_linear_f16(&mut bufs, &l.o_proj)?,
                q_norm: None,
                k_norm: None,
                attn_scale: Some(bufs.f32(&l.attn_scale)?),
                gu_proj: GpuWeight::from_concat_f16(&mut bufs, &[&l.gate_proj, &l.up_proj])?,
                down_proj: GpuWeight::from_linear_f16(&mut bufs, &l.down_proj)?,
                mlp_scale: Some(bufs.f32(&l.mlp_scale)?),
                k_cache: bufs.zero_f16(pt_slot_cap * vc.kv_dim())?,
                v_cache: bufs.zero_f16(pt_slot_cap * vc.kv_dim())?,
            });
        }
        let voc_pt_norm = bufs.f32(&voc_cpu.pt_norm)?;
        let voc_pt_out = GpuWeight::from_linear_f16(&mut bufs, &voc_cpu.pt_out_proj)?;
        let voc_pt_k_tmp = bufs.zero_f16(vc.sliding_window * vc.kv_dim())?;
        let voc_pt_v_tmp = bufs.zero_f16(vc.sliding_window * vc.kv_dim())?;
        let voc_up = [
            (
                upload_conv_t(&mut bufs, &voc_cpu.upsample[0].0.w)?,
                upload_convnext(&mut bufs, &voc_cpu.upsample[0].1)?,
            ),
            (
                upload_conv_t(&mut bufs, &voc_cpu.upsample[1].0.w)?,
                upload_convnext(&mut bufs, &voc_cpu.upsample[1].1)?,
            ),
        ];
        let voc_init_conv = upload_conv(&mut bufs, &voc_cpu.init_conv.w, false)?;
        let voc_blocks = [
            upload_decoder_block(&mut bufs, &voc_cpu.blocks[0])?,
            upload_decoder_block(&mut bufs, &voc_cpu.blocks[1])?,
            upload_decoder_block(&mut bufs, &voc_cpu.blocks[2])?,
            upload_decoder_block(&mut bufs, &voc_cpu.blocks[3])?,
        ];
        let voc_out_snake = upload_snake(&mut bufs, &voc_cpu.out_snake)?;
        let voc_out_conv = upload_conv(&mut bufs, &voc_cpu.out_conv.w, false)?;

        // Talker scratch (prefill chunk of 16 rows + decode)
        let t_x = bufs.zero_f32(PREFILL_CHUNK * h)?;
        let rope_table = |max_pos: usize, hd: usize, theta: f32| -> Vec<f32> {
            let half = hd / 2;
            let mut t = vec![0.0f32; max_pos * half * 2];
            let th = theta as f64;
            for pos in 0..max_pos {
                for i in 0..half {
                    let freq = 1.0f64 / th.powf((2 * i) as f64 / hd as f64);
                    let ang = pos as f64 * freq;
                    let (sn, cs) = ang.sin_cos();
                    t[2 * (pos * half + i)] = cs as f32;
                    t[2 * (pos * half + i) + 1] = sn as f32;
                }
            }
            t
        };
        let t_rope_tab = bufs.f32(&rope_table(MAX_TALKER_POS, tc.head_dim, tc.rope_theta))?;
        let cp_rope_tab = bufs.f32(&rope_table(MAX_CP_POS, cpc.head_dim, cpc.rope_theta))?;

        let t_scratch = TScratch {
            nx: bufs.zero_f32(PREFILL_CHUNK * h)?,
            qkv: bufs.zero_f32(PREFILL_CHUNK * (q_dim + 2 * kv_dim))?,
            q: bufs.zero_f32(PREFILL_CHUNK * q_dim)?,
            ao: bufs.zero_f32(PREFILL_CHUNK * q_dim)?,
            o: bufs.zero_f32(PREFILL_CHUNK * h)?,
            gu: bufs.zero_f32(PREFILL_CHUNK * 2 * inter)?,
            swi: bufs.zero_f32(PREFILL_CHUNK * inter)?,
            down: bufs.zero_f32(PREFILL_CHUNK * h)?,
            logits: bufs.zero_f32(tc.vocab_size)?,
        };

        // Code Predictor scratch (at most 2 rows)
        let cp_in = bufs.zero_f32(2 * th)?;
        let cp_x = bufs.zero_f32(2 * ch)?;
        let cp_scratch = TScratch {
            nx: bufs.zero_f32(2 * ch)?,
            qkv: bufs.zero_f32(2 * (cq_dim + 2 * ckv_dim))?,
            q: bufs.zero_f32(2 * cq_dim)?,
            ao: bufs.zero_f32(2 * cq_dim)?,
            o: bufs.zero_f32(2 * ch)?,
            gu: bufs.zero_f32(2 * 2 * c_inter)?,
            swi: bufs.zero_f32(2 * c_inter)?,
            down: bufs.zero_f32(2 * ch)?,
            logits: bufs.zero_f32(cpc.vocab_size)?,
        };
        let t_pos = bufs.zero_u32(4)?;
        let tts_pad_gpu = bufs.f32(&tts_pad)?;
        let codec_emb_gpu = bufs.f32(&codec_embedding)?;
        let cp_codes_gpu = bufs.zero_u32(n_res + 4)?;
        let cp_rng_gpu = bufs.zero_f32(n_res.max(1))?;
        let cp_cfg_gpu = bufs.zero_u32(8)?;

        // Vocoder scratch
        let voc_codes = bufs.zero_u32(voc_max_chunk * vc.num_quantizers)?;
        let t_up0 = voc_max_chunk * vc.upsampling_ratios[0];
        let t_up1 = t_up0 * vc.upsampling_ratios[1];
        let t_b0 = t_up1 * vc.upsample_rates[0];
        let t_b1 = t_b0 * vc.upsample_rates[1];
        let t_b2 = t_b1 * vc.upsample_rates[2];
        let t_b3 = t_b2 * vc.upsample_rates[3];
        let max_elems_a = (t_b0 * (vc.decoder_dim / 2))
            .max(t_b1 * (vc.decoder_dim / 4))
            .max(t_b2 * (vc.decoder_dim / 8))
            .max(t_b3 * (vc.decoder_dim / 16))
            .max(t_up1 * vc.decoder_dim)
            .max(t_up1 * vc.latent_dim * 4)
            .max(voc_max_chunk * vc.codebook_dim.max(2 * vc.rvq_dim()))
            .max(1);
        let vo_a = bufs.zero_f32(max_elems_a)?;
        let vo_b = bufs.zero_f32(max_elems_a)?;
        let vo_c = bufs.zero_f32(max_elems_a)?;
        let pt_x = bufs.zero_f32(voc_max_chunk * vc.hidden_size)?;
        let pt_nx = bufs.zero_f32(voc_max_chunk * vc.hidden_size)?;
        let pt_qkv = bufs.zero_f32(voc_max_chunk * (vc.q_dim() + 2 * vc.kv_dim()))?;
        let pt_q = bufs.zero_f32(voc_max_chunk * vc.q_dim())?;
        let pt_ao = bufs.zero_f32(voc_max_chunk * vc.q_dim())?;
        let pt_o = bufs.zero_f32(voc_max_chunk * vc.hidden_size)?;
        let pt_gu = bufs.zero_f32(voc_max_chunk * 2 * vc.intermediate_size)?;
        let pt_swi = bufs.zero_f32(voc_max_chunk * vc.intermediate_size)?;
        let pt_down = bufs.zero_f32(voc_max_chunk * vc.hidden_size)?;

        let gpu_mem_bytes: u64 = bufs.keep.iter().map(|b| b.len() as u64).sum();

        let e = Self {
            cfg,
            quant,
            bufs,
            kernels,
            stream,
            device_name,
            gpu_mem_bytes,
            speaker_encoder,
            text_embedding,
            codec_embedding,
            tts_bos,
            tts_eos,
            tts_pad,
            tp,
            prefix_cache: RefCell::new(None),
            talker_layers,
            t_final_norm,
            t_codec_head,
            t_x,
            t_scratch,
            t_pos,
            tts_pad_gpu,
            codec_emb_gpu,
            talker_graph: None,
            t_rope_tab,
            cp_rope_tab,
            cp_small_to_mtp,
            cp_layers,
            cp_final_norm,
            cp_lm_heads,
            cp_emb_gpu,
            cp_in,
            cp_x,
            cp_scratch,
            cp_codes_gpu,
            cp_rng_gpu,
            cp_cfg_gpu,
            cp_cfg_cached: RefCell::new(None),
            cp_graph: None,
            voc: VocCuda {
                sem_cb,
                ac_cbs,
                w_sem,
                b_sem,
                w_ac,
                b_ac,
                pre_conv: voc_pre_conv,
                pt_in: voc_pt_in,
                pt_layers: voc_pt_layers,
                pt_norm: voc_pt_norm,
                pt_out: voc_pt_out,
                pt_k_tmp: voc_pt_k_tmp,
                pt_v_tmp: voc_pt_v_tmp,
                up: voc_up,
                init_conv: voc_init_conv,
                blocks: voc_blocks,
                out_snake: voc_out_snake,
                out_conv: voc_out_conv,
                codes: voc_codes,
                a: vo_a,
                b: vo_b,
                c: vo_c,
                pt_x,
                pt_nx,
                pt_qkv,
                pt_q,
                pt_ao,
                pt_o,
                pt_gu,
                pt_swi,
                pt_down,
                max_chunk: voc_max_chunk,
            },
            voc_abs_pos: 0,
            voc_hist_len: 0,
            voc_dirty: false,
        };
        me_sync_and_capture(e)
    }

    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.cfg
    }

    pub fn quant(&self) -> TtsQuant {
        self.quant
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn encode_speaker_24k(&self, pcm_24k: &[f32]) -> Result<Vec<f32>> {
        let se = self
            .speaker_encoder
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("speaker encoder not available for this model variant"))?;
        let (mel, n_frames) = mel_spectrogram_24k(pcm_24k)?;
        se.forward(&mel, n_frames)
    }

    pub fn reset_vocoder_state(&mut self) {
        if !self.voc_dirty {
            return;
        }
        self.voc_abs_pos = 0;
        self.voc_hist_len = 0;
        let zero = |i: usize| -> Result<()> {
            self.bufs.keep[i].zero()
        };
        let _ = zero(self.voc.pre_conv.hist);
        let _ = zero(self.voc.pre_conv.hist_tmp);
        for l in &self.voc.pt_layers {
            let _ = zero(l.k_cache);
            let _ = zero(l.v_cache);
        }
        for (_, cnx) in &self.voc.up {
            let _ = zero(cnx.dw.hist);
            let _ = zero(cnx.dw.hist_tmp);
        }
        let _ = zero(self.voc.init_conv.hist);
        let _ = zero(self.voc.init_conv.hist_tmp);
        for blk in &self.voc.blocks {
            if let Some(c) = blk.up.carry_in {
                let _ = zero(c);
            }
            if let Some(c) = blk.up.carry_out {
                let _ = zero(c);
            }
            for u in &blk.units {
                let _ = zero(u.conv1.hist);
                let _ = zero(u.conv1.hist_tmp);
                let _ = zero(u.conv2.hist);
                let _ = zero(u.conv2.hist_tmp);
            }
        }
        let _ = zero(self.voc.out_conv.hist);
        let _ = zero(self.voc.out_conv.hist_tmp);
        self.voc_dirty = false;
    }

    pub fn talker_codec_embed_row(&self, code: u32) -> &[f32] {
        let h = self.cfg.talker.hidden_size;
        &self.codec_embedding[(code as usize) * h..(code as usize + 1) * h]
    }

    /// Run the Talker transformer stack on `seq_len` rows at `pos` (writing KV slots
    /// `pos..pos+seq_len`) and read back `(logits, last_hidden)`.
    pub fn talker_forward(&self, seq_len: usize, pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let tc = &self.cfg.talker;
        let dims = LayerDims {
            n_q: tc.num_attention_heads,
            n_kv: tc.num_key_value_heads,
            hd: tc.head_dim,
            inter: tc.intermediate_size,
            eps: tc.rms_norm_eps,
            rope_theta: tc.rope_theta,
        };
        let r = self.runner();
        r.transformer_forward(
            &self.talker_layers,
            self.t_final_norm,
            Some(&self.t_codec_head),
            self.t_x,
            seq_len,
            tc.hidden_size,
            &dims,
            MAX_TALKER_POS,
            pos,
            pos,
            0,
            true,
            0,
            0,
            self.bufs.ptr(self.t_rope_tab),
            &self.t_scratch,
        )?;
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; tc.vocab_size];
        self.bufs.read_f32(self.t_scratch.logits, 0, &mut logits)?;
        let mut hidden = vec![0.0f32; tc.hidden_size];
        self.bufs
            .read_f32(self.t_scratch.nx, (seq_len - 1) * tc.hidden_size, &mut hidden)?;
        Ok((logits, hidden))
    }

    /// Capture the 28-layer single-token Talker decode step into a reusable CUDA graph.
    /// The position is read from the `t_pos` device buffer so one graph serves every token.
    fn capture_talker_decode_graph(&self) -> Result<GraphExec> {
        let tc = &self.cfg.talker;
        let dims = LayerDims {
            n_q: tc.num_attention_heads,
            n_kv: tc.num_key_value_heads,
            hd: tc.head_dim,
            inter: tc.intermediate_size,
            eps: tc.rms_norm_eps,
            rope_theta: tc.rope_theta,
        };
        let pos_ptr = self.bufs.ptr(self.t_pos);
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        let r = self.runner();
        r.transformer_forward(
            &self.talker_layers,
            self.t_final_norm,
            Some(&self.t_codec_head),
            self.t_x,
            1,
            tc.hidden_size,
            &dims,
            MAX_TALKER_POS,
            0,
            0,
            0,
            true,
            pos_ptr,
            pos_ptr,
            self.bufs.ptr(self.t_rope_tab),
            &self.t_scratch,
        )?;
        let ge = cap.end()?.instantiate(0)?;
        ge.upload(&self.stream)?;
        Ok(ge)
    }

    /// Temporary debug probe: run the full CP step-0 transformer (seq_len=2) and return logits.
    pub fn debug_cp_step0(&self, step0_in: &[f32]) -> Result<Vec<f32>> {
        let cpc = &self.cfg.talker.code_predictor_config;
        let th = self.cfg.talker.hidden_size;
        let ch = cpc.hidden_size;
        ensure!(step0_in.len() == 2 * th, "expected 2 rows of {th}");
        self.bufs.write_f32(self.cp_in, 0, &step0_in[..th])?;
        self.bufs.write_f32(self.cp_in, th, &step0_in[th..2 * th])?;
        let dims = LayerDims {
            n_q: cpc.num_attention_heads,
            n_kv: cpc.num_key_value_heads,
            hd: cpc.head_dim,
            inter: cpc.intermediate_size,
            eps: cpc.rms_norm_eps,
            rope_theta: cpc.rope_theta,
        };
        let r = self.runner();
        r.transformer_forward(
            &self.cp_layers,
            self.cp_final_norm,
            Some(&self.cp_lm_heads[0]),
            self.cp_in,
            2,
            ch,
            &dims,
            MAX_CP_POS,
            0,
            0,
            0,
            true,
            0,
            0,
            self.bufs.ptr(self.cp_rope_tab),
            &self.cp_scratch,
        )?;
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; cpc.vocab_size];
        self.bufs.read_f32(self.cp_scratch.logits, 0, &mut logits)?;
        Ok(logits)
    }

    /// Replay the captured Talker decode graph for the embedding already in `t_x` at position `pos`.
    pub fn talker_decode_step(&self, pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(pos < MAX_TALKER_POS, "Talker context limit reached ({MAX_TALKER_POS})");
        let g = self
            .talker_graph
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("talker decode graph not captured"))?;
        self.bufs.write_u32(self.t_pos, 0, &[pos as u32])?;
        g.launch(&self.stream)?;
        self.stream.synchronize()?;
        let tc = &self.cfg.talker;
        let mut logits = vec![0.0f32; tc.vocab_size];
        self.bufs.read_f32(self.t_scratch.logits, 0, &mut logits)?;
        let mut hidden = vec![0.0f32; tc.hidden_size];
        self.bufs.read_f32(self.t_scratch.nx, 0, &mut hidden)?;
        Ok((logits, hidden))
    }

    /// Capture the full 15-step Code Predictor chain (per-step transformer + on-GPU sampling +
    /// embedding gather, then the fused next-Talker-embedding accumulation into `t_x`).
    fn capture_cp_graph(&self) -> Result<GraphExec> {
        let cpc = &self.cfg.talker.code_predictor_config;
        let th = self.cfg.talker.hidden_size;
        let ch = cpc.hidden_size;
        let n_res = self.cfg.talker.num_code_groups - 1;
        let cp_vocab = cpc.vocab_size;
        ensure!(self.cp_lm_heads.len() == n_res, "code predictor head count mismatch");
        let dims = LayerDims {
            n_q: cpc.num_attention_heads,
            n_kv: cpc.num_key_value_heads,
            hd: cpc.head_dim,
            inter: cpc.intermediate_size,
            eps: cpc.rms_norm_eps,
            rope_theta: cpc.rope_theta,
        };
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        let r = self.runner();
        for step in 0..n_res {
            let (seq_len, x_buf) = if step == 0 {
                if let Some(proj) = &self.cp_small_to_mtp {
                    r.gemm(proj, self.bufs.ptr(self.cp_in), self.bufs.ptr(self.cp_x), 2)?;
                    (2usize, self.cp_x)
                } else {
                    (2usize, self.cp_in)
                }
            } else {
                r.cp_gather_embed(
                    self.bufs.ptr(self.cp_emb_gpu),
                    self.bufs.ptr(self.cp_codes_gpu),
                    self.bufs.ptr(self.cp_in),
                    th,
                    step - 1,
                    cp_vocab,
                    step,
                )?;
                if let Some(proj) = &self.cp_small_to_mtp {
                    r.gemm(proj, self.bufs.ptr(self.cp_in), self.bufs.ptr(self.cp_x), 1)?;
                    (1usize, self.cp_x)
                } else {
                    (1usize, self.cp_in)
                }
            };
            let pos = if step == 0 { 0 } else { step + 1 };
            r.transformer_forward(
                &self.cp_layers,
                self.cp_final_norm,
                Some(&self.cp_lm_heads[step]),
                x_buf,
                seq_len,
                ch,
                &dims,
                MAX_CP_POS,
                pos,
                pos,
                0,
                true,
                0,
                0,
                self.bufs.ptr(self.cp_rope_tab),
                &self.cp_scratch,
            )?;
            r.sample(
                self.bufs.ptr(self.cp_scratch.logits),
                self.bufs.ptr(self.cp_codes_gpu),
                self.bufs.ptr(self.cp_rng_gpu),
                self.bufs.ptr(self.cp_cfg_gpu),
                step,
                step + 1,
            )?;
        }
        r.next_embed(
            self.bufs.ptr(self.tts_pad_gpu),
            self.bufs.ptr(self.codec_emb_gpu),
            self.bufs.ptr(self.cp_emb_gpu),
            self.bufs.ptr(self.cp_codes_gpu),
            self.bufs.ptr(self.t_x),
            th,
            n_res,
            cp_vocab,
        )?;
        let ge = cap.end()?.instantiate(0)?;
        ge.upload(&self.stream)?;
        Ok(ge)
    }

    /// Run `prefill` rows starting at `start_pos` in chunks of up to `PREFILL_CHUNK`.
    pub fn talker_prefill_from(&self, prefill: &[f32], prefill_len: usize, start_pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.cfg.talker.hidden_size;
        let mut pos = start_pos;
        let mut last_logits = Vec::new();
        let mut last_hidden = Vec::new();
        while pos < prefill_len {
            let chunk = (prefill_len - pos).min(PREFILL_CHUNK);
            self.bufs.write_f32(self.t_x, 0, &prefill[pos * h..(pos + chunk) * h])?;
            let (lg, hd) = self.talker_forward(chunk, pos)?;
            last_logits = lg;
            last_hidden = hd;
            pos += chunk;
        }
        Ok((last_logits, last_hidden))
    }

    /// Run the 15 Code Predictor micro-steps for one frame; returns `[c0, c1..c15]`.
    pub fn predict_frame(
        &self,
        c0: u32,
        last_talker_hidden: &[f32],
        c0_embed: &[f32],
        sample_params: &TtsSampleParams,
        rng: &mut TtsRng,
    ) -> Result<Vec<u32>> {
        self.predict_frame_capture(c0, last_talker_hidden, c0_embed, sample_params, rng, None)
    }

    /// Same as [`Self::predict_frame`], optionally capturing each step's logits (for parity tests).
    pub fn predict_frame_capture(
        &self,
        c0: u32,
        last_talker_hidden: &[f32],
        c0_embed: &[f32],
        sample_params: &TtsSampleParams,
        rng: &mut TtsRng,
        mut capture_logits: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<u32>> {
        let cpc = &self.cfg.talker.code_predictor_config;
        let n_q = self.cfg.talker.num_code_groups;
        let n_res = n_q - 1;
        let th = self.cfg.talker.hidden_size;
        let ch = cpc.hidden_size;
        let cp_vocab = cpc.vocab_size;
        let mut cp_params = *sample_params;
        cp_params.repetition_penalty = 1.0;
        let dims = LayerDims {
            n_q: cpc.num_attention_heads,
            n_kv: cpc.num_key_value_heads,
            hd: cpc.head_dim,
            inter: cpc.intermediate_size,
            eps: cpc.rms_norm_eps,
            rope_theta: cpc.rope_theta,
        };
        let greedy = sample_params.temperature <= 0.0 || !sample_params.temperature.is_finite();
        if let Some(g) = &self.cp_graph {
            if capture_logits.is_none() && (greedy || (1..=64).contains(&sample_params.top_k)) {
                ensure!(
                    last_talker_hidden.len() == th && c0_embed.len() == th,
                    "code predictor input width mismatch"
                );
                let mut in_buf = Vec::with_capacity(2 * th);
                in_buf.extend_from_slice(last_talker_hidden);
                in_buf.extend_from_slice(c0_embed);
                self.bufs.write_f32(self.cp_in, 0, &in_buf)?;
                self.bufs.write_u32(self.cp_codes_gpu, 0, &[c0])?;
                let inv_temp = if greedy { 0.0f32 } else { 1.0f32 / sample_params.temperature };
                let cfg: [u32; 5] = [
                    inv_temp.to_bits(),
                    sample_params.top_k.min(64) as u32,
                    sample_params.top_p.to_bits(),
                    cp_vocab as u32,
                    u32::from(greedy),
                ];
                let mut cached = self.cp_cfg_cached.borrow_mut();
                if *cached != Some(cfg) {
                    self.bufs.write_bytes(self.cp_cfg_gpu, 0, bytemuck::cast_slice(&cfg))?;
                    *cached = Some(cfg);
                }
                drop(cached);
                if !greedy {
                    let mut us = vec![0.0f32; n_res];
                    for u in &mut us {
                        *u = rng.next_f64() as f32;
                    }
                    self.bufs.write_f32(self.cp_rng_gpu, 0, &us)?;
                }
                g.launch(&self.stream)?;
                self.stream.synchronize()?;
                let mut raw = vec![0u32; n_q];
                self.bufs.read_u32(self.cp_codes_gpu, 0, &mut raw)?;
                raw[0] = c0;
                return Ok(raw);
            }
        }
        let mut codes = Vec::with_capacity(n_q);
        codes.push(c0);
        let r = self.runner();
        // Step 0 input: [last_talker_hidden, c0_embed]
        self.bufs.write_f32(self.cp_in, 0, last_talker_hidden)?;
        self.bufs.write_f32(self.cp_in, th, c0_embed)?;
        for step in 0..n_res {
            let (seq_len, x_buf) = if step == 0 {
                if let Some(proj) = &self.cp_small_to_mtp {
                    r.gemm(proj, self.bufs.ptr(self.cp_in), self.bufs.ptr(self.cp_x), 2)?;
                    (2usize, self.cp_x)
                } else {
                    (2usize, self.cp_in)
                }
            } else {
                let prev = *codes.last().unwrap() as usize;
                let row_off = ((step - 1) * cp_vocab + prev) * th;
                let src = self.bufs.ptr(self.cp_emb_gpu) + (row_off * 4) as u64;
                let dst = self.bufs.ptr(self.cp_in);
                copy_dtod_async(dst, src, th * 4, &self.stream)?;
                if let Some(proj) = &self.cp_small_to_mtp {
                    r.gemm(proj, dst, self.bufs.ptr(self.cp_x), 1)?;
                    (1usize, self.cp_x)
                } else {
                    (1usize, self.cp_in)
                }
            };
            let pos = if step == 0 { 0 } else { step + 1 };
            r.transformer_forward(
                &self.cp_layers,
                self.cp_final_norm,
                Some(&self.cp_lm_heads[step]),
                x_buf,
                seq_len,
                ch,
                &dims,
                MAX_CP_POS,
                pos,
                pos,
                0,
                true,
                0,
                0,
                self.bufs.ptr(self.cp_rope_tab),
                &self.cp_scratch,
            )?;
            self.stream.synchronize()?;
            let mut logits = vec![0.0f32; cp_vocab];
            self.bufs.read_f32(self.cp_scratch.logits, 0, &mut logits)?;
            let next_c = sample_logits(&logits, &cp_params, rng);
            if let Some(cap) = capture_logits.as_deref_mut() {
                cap.push(logits);
            }
            codes.push(next_c);
        }
        Ok(codes)
    }

    /// Incrementally decode `frames` (each 16 codes) into `1920 * frames.len()` 24 kHz samples.
    pub fn vocoder_step(&mut self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        let t0 = frames.len();
        if t0 == 0 {
            return Ok(Vec::new());
        }
        ensure!(t0 <= self.voc.max_chunk, "vocoder chunk {t0} exceeds max {}", self.voc.max_chunk);
        let vc = self.cfg.vocoder.clone();
        let n_q = vc.num_quantizers;
        let mut flat = Vec::with_capacity(t0 * n_q);
        for f in frames {
            ensure!(f.len() == n_q, "vocoder frame code count mismatch");
            for &c in f {
                ensure!((c as usize) < vc.codebook_size, "vocoder code {c} out of range");
                flat.push(c);
            }
        }
        let voc_abs_pos = self.voc_abs_pos;
        let voc_hist_len = self.voc_hist_len;
        self.bufs.write_u32(self.voc.codes, 0, &flat)?;
        let r = self.runner();
        let v = &self.voc;
        let prof = std::env::var_os("LUNATIC_TTS_PROFILE").is_some();
        let mut marks: Vec<(&'static str, Event)> = Vec::new();
        let mut evs_cur: Option<Event> = None;
        let mut mark = |name: &'static str, marks: &mut Vec<(&'static str, Event)>| {
            if prof {
                if let Ok(ev) = Event::new_timed(&self.bufs.ctx) {
                    let _ = ev.record(&self.stream);
                    marks.push((name, ev));
                }
            }
            let _ = &mut evs_cur;
        };

        // 1. SplitRVQ gather -> vo_a, dual projection -> vo_b
        let rvq_d = vc.rvq_dim();
        let n_ac = vc.num_quantizers - 1;
        {
            let mut a = TtsOpArgs {
                b0: self.bufs.ptr(v.codes),
                b1: self.bufs.ptr(v.sem_cb),
                b2: self.bufs.ptr(v.ac_cbs),
                b3: self.bufs.ptr(v.a),
                a0: t0 as u32,
                a1: rvq_d as u32,
                a2: vc.codebook_size as u32,
                a3: n_ac as u32,
                ..Default::default()
            };
            r.launch("tts_splitrvq_gather", [(rvq_d as u32).div_ceil(256).max(1), t0 as u32, 1], [256, 1, 1], &mut a)?;
        }
        {
            let mut a = TtsOpArgs {
                b0: self.bufs.ptr(v.a),
                b1: self.bufs.ptr(v.w_sem),
                b2: self.bufs.ptr(v.b_sem),
                b3: self.bufs.ptr(v.w_ac),
                b4: self.bufs.ptr(v.b_ac),
                b5: self.bufs.ptr(v.b),
                a0: rvq_d as u32,
                a1: vc.codebook_dim as u32,
                a2: t0 as u32,
                ..Default::default()
            };
            r.launch("tts_dual_rvq_proj", [t0 as u32, vc.codebook_dim as u32, 1], [128, 1, 1], &mut a)?;
        }

        mark("rvq", &mut marks);
        // 2. pre_conv (vo_b -> vo_a) + 3. pre_transformer input_proj (vo_a -> pt_x)
        r.causal_conv(&v.pre_conv, v.b, v.a, t0)?;
        mark("pre_conv", &mut marks);
        r.gemm_hmma(&v.pt_in, self.bufs.ptr(v.a), self.bufs.ptr(v.pt_x), t0)?;
        mark("pt_in", &mut marks);

        // 4. 8L SWA pre_transformer
        let pt_h = vc.hidden_size;
        let pt_inter = vc.intermediate_size;
        let pt_kv_dim = vc.kv_dim();
        let pt_window = vc.sliding_window;
        let pt_scale = 1.0f32 / (vc.head_dim as f32).sqrt();
        let pt_slot_cap = pt_window + v.max_chunk;
        let total_k = voc_hist_len + t0;
        let keep = total_k.min(pt_window.saturating_sub(1));
        for l in &v.pt_layers {
            r.rmsnorm(
                self.bufs.ptr(v.pt_x),
                self.bufs.ptr(l.input_norm),
                self.bufs.ptr(v.pt_nx),
                t0,
                pt_h,
                vc.rms_norm_eps,
            )?;
            r.gemm_hmma(&l.qkv_proj, self.bufs.ptr(v.pt_nx), self.bufs.ptr(v.pt_qkv), t0)?;
            r.qkv_rope(
                self.bufs.ptr(v.pt_qkv),
                self.bufs.ptr(v.pt_q),
                0,
                0,
                self.bufs.ptr(l.k_cache),
                self.bufs.ptr(l.v_cache),
                vc.num_attention_heads,
                vc.num_key_value_heads,
                vc.head_dim,
                t0,
                false,
                pt_slot_cap,
                vc.rms_norm_eps,
                vc.rope_theta,
                voc_abs_pos,
                voc_hist_len,
                0,
            )?;
            r.attn(
                self.bufs.ptr(v.pt_q),
                self.bufs.ptr(l.k_cache),
                self.bufs.ptr(l.v_cache),
                self.bufs.ptr(v.pt_ao),
                vc.num_attention_heads,
                vc.num_key_value_heads,
                vc.head_dim,
                t0,
                pt_window as u32,
                voc_hist_len,
                pt_scale,
                0,
            )?;
            r.gemm_hmma(&l.o_proj, self.bufs.ptr(v.pt_ao), self.bufs.ptr(v.pt_o), t0)?;
            r.res_add(
                self.bufs.ptr(v.pt_x),
                self.bufs.ptr(v.pt_o),
                self.bufs.ptr(l.attn_scale.unwrap()),
                t0 * pt_h,
                pt_h,
            )?;
            // Race-free SWA KV tail shift for the next chunk
            if keep > 0 {
                let elems = keep * pt_kv_dim;
                let g = (elems as u32).div_ceil(256).max(1);
                let mut a = TtsOpArgs {
                    b0: self.bufs.ptr(l.k_cache),
                    b1: self.bufs.ptr(v.pt_k_tmp),
                    a0: pt_kv_dim as u32,
                    a1: pt_window as u32,
                    a2: total_k as u32,
                    ..Default::default()
                };
                r.launch("tts_kv_shift", [g, 1, 1], [256, 1, 1], &mut a)?;
                a.b0 = self.bufs.ptr(l.v_cache);
                a.b1 = self.bufs.ptr(v.pt_v_tmp);
                r.launch("tts_kv_shift", [g, 1, 1], [256, 1, 1], &mut a)?;
                copy_dtod_async(
                    self.bufs.ptr(l.k_cache),
                    self.bufs.ptr(v.pt_k_tmp),
                    elems * 2,
                    &self.stream,
                )?;
                copy_dtod_async(
                    self.bufs.ptr(l.v_cache),
                    self.bufs.ptr(v.pt_v_tmp),
                    elems * 2,
                    &self.stream,
                )?;
            }
            r.rmsnorm(
                self.bufs.ptr(v.pt_x),
                self.bufs.ptr(l.post_norm),
                self.bufs.ptr(v.pt_nx),
                t0,
                pt_h,
                vc.rms_norm_eps,
            )?;
            r.gemm_hmma(&l.gu_proj, self.bufs.ptr(v.pt_nx), self.bufs.ptr(v.pt_gu), t0)?;
            r.swiglu(self.bufs.ptr(v.pt_gu), self.bufs.ptr(v.pt_swi), pt_inter, t0)?;
            r.gemm_hmma(&l.down_proj, self.bufs.ptr(v.pt_swi), self.bufs.ptr(v.pt_down), t0)?;
            r.res_add(
                self.bufs.ptr(v.pt_x),
                self.bufs.ptr(v.pt_down),
                self.bufs.ptr(l.mlp_scale.unwrap()),
                t0 * pt_h,
                pt_h,
            )?;
        }
        r.rmsnorm(
            self.bufs.ptr(v.pt_x),
            self.bufs.ptr(v.pt_norm),
            self.bufs.ptr(v.pt_nx),
            t0,
            pt_h,
            vc.rms_norm_eps,
        )?;
        r.gemm_hmma(&v.pt_out, self.bufs.ptr(v.pt_nx), self.bufs.ptr(v.a), t0)?;
        mark("pt_layers+out", &mut marks);

        // 5. 2x upsample (stateless TransposeConv + ConvNeXtBlock)
        let mut cur_t = t0;
        for (up, cnx) in &v.up {
            r.conv_t_stateless(up, v.a, v.b, cur_t)?;
            let next_t = cur_t * up.stride;
            r.causal_conv(&cnx.dw, v.b, v.c, next_t)?;
            r.layernorm(
                self.bufs.ptr(v.c),
                self.bufs.ptr(cnx.ln_w),
                self.bufs.ptr(cnx.ln_b),
                self.bufs.ptr(v.a),
                next_t,
                cnx.dim,
                1e-6,
            )?;
            r.gemm_hmma(&cnx.pw1, self.bufs.ptr(v.a), self.bufs.ptr(v.c), next_t)?;
            r.gelu(self.bufs.ptr(v.c), next_t * cnx.dim * 4)?;
            r.gemm_hmma(&cnx.pw2, self.bufs.ptr(v.c), self.bufs.ptr(v.a), next_t)?;
            r.res_add(
                self.bufs.ptr(v.b),
                self.bufs.ptr(v.a),
                self.bufs.ptr(cnx.gamma),
                next_t * cnx.dim,
                cnx.dim,
            )?;
            copy_dtod_async(
                self.bufs.ptr(v.a),
                self.bufs.ptr(v.b),
                next_t * cnx.dim * 4,
                &self.stream,
            )?;
            cur_t = next_t;
        }

        mark("upsample+convnext", &mut marks);

        // 6. init_conv
        r.causal_conv(&v.init_conv, v.a, v.b, cur_t)?;
        mark("init_conv", &mut marks);

        // 7. 4x DecoderBlock (input/output in vo_b)
        for blk in &v.blocks {
            r.snake(
                self.bufs.ptr(v.b),
                self.bufs.ptr(blk.snake.exp_alpha),
                self.bufs.ptr(blk.snake.inv_beta),
                self.bufs.ptr(v.a),
                blk.in_dim,
                cur_t,
            )?;
            mark("db_snake0", &mut marks);
            r.conv_t_oa(&blk.up, v.a, v.b, cur_t)?;
            mark("db_up", &mut marks);
            let next_t = cur_t * blk.up.stride;
            for u in &blk.units {
                r.snake(
                    self.bufs.ptr(v.b),
                    self.bufs.ptr(u.act1.exp_alpha),
                    self.bufs.ptr(u.act1.inv_beta),
                    self.bufs.ptr(v.a),
                    u.dim,
                    next_t,
                )?;
                r.causal_conv(&u.conv1, v.a, v.c, next_t)?;
                mark("db_conv1", &mut marks);
                r.snake(
                    self.bufs.ptr(v.c),
                    self.bufs.ptr(u.act2.exp_alpha),
                    self.bufs.ptr(u.act2.inv_beta),
                    self.bufs.ptr(v.a),
                    u.dim,
                    next_t,
                )?;
                r.causal_conv(&u.conv2, v.a, v.c, next_t)?;
                mark("db_conv2", &mut marks);
                r.res_add(
                    self.bufs.ptr(v.b),
                    self.bufs.ptr(v.c),
                    0,
                    next_t * u.dim,
                    u.dim,
                )?;
                mark("db_res_add", &mut marks);
            }
            cur_t = next_t;
        }
        mark("decoder_blocks", &mut marks);

        // 8. out_snake, out_conv, clamp
        r.snake(
            self.bufs.ptr(v.b),
            self.bufs.ptr(v.out_snake.exp_alpha),
            self.bufs.ptr(v.out_snake.inv_beta),
            self.bufs.ptr(v.a),
            v.out_snake.c,
            cur_t,
        )?;
        r.causal_conv(&v.out_conv, v.a, v.b, cur_t)?;
        r.clamp(self.bufs.ptr(v.b), cur_t)?;

        mark("out_snake+conv+clamp", &mut marks);
        self.stream.synchronize()?;
        if prof && marks.len() > 1 {
            let mut agg: Vec<(&'static str, f32)> = Vec::new();
            for i in 1..marks.len() {
                let ms = marks[i].1.elapsed_ms(&marks[i - 1].1).unwrap_or(0.0);
                if let Some(e) = agg.iter_mut().find(|e| e.0 == marks[i].0) {
                    e.1 += ms;
                } else {
                    agg.push((marks[i].0, ms));
                }
            }
            let mut line = format!("vocoder_step t0={t0}:");
            for (name, ms) in agg {
                line.push_str(&format!(" {name}={ms:.2}ms"));
            }
            eprintln!("{line}");
        }
        let n_samples = t0 * vc.total_upsample();
        let mut wav = vec![0.0f32; n_samples];
        // out_conv wrote to vo_b (its output buffer)
        self.bufs.read_f32(v.b, 0, &mut wav)?;

        let max_keep = pt_window.saturating_sub(1);
        self.voc_hist_len = (voc_hist_len + t0).min(max_keep);
        self.voc_abs_pos += t0;
        self.voc_dirty = true;
        Ok(wav)
    }

    /// GPU FP32 text-token projection (`text_embedding -> linear_fc1 + SiLU -> linear_fc2`).
    fn project_text_ids(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let th = self.cfg.talker.text_hidden_size;
        let h = self.cfg.talker.hidden_size;
        let vocab = self.cfg.talker.text_vocab_size;
        let mut out = vec![0.0f32; ids.len() * h];
        if ids.is_empty() {
            return Ok(out);
        }
        let r = self.runner();
        let mut in_buf = Vec::new();
        let mut pos = 0usize;
        while pos < ids.len() {
            let chunk = (ids.len() - pos).min(TP_MAX_ROWS);
            in_buf.clear();
            in_buf.reserve(chunk * th);
            for r in 0..chunk {
                let id = ids[pos + r] as usize;
                ensure!(id < vocab, "token id {id} out of text vocab");
                in_buf.extend_from_slice(&self.text_embedding[id * th..(id + 1) * th]);
            }
            self.bufs.write_f32(self.tp.tp_in, 0, &in_buf)?;
            let mut a1 = TtsOpArgs {
                b0: self.bufs.ptr(self.tp.tp_in),
                b1: self.bufs.ptr(self.tp.fc1_w),
                b2: self.bufs.ptr(self.tp.fc1_b),
                b3: self.bufs.ptr(self.tp.tp_mid),
                a0: th as u32,
                a1: self.tp.fc1_out as u32,
                a2: chunk as u32,
                a3: 1,
                ..Default::default()
            };
            r.launch(
                "tts_gemm_f32",
                [self.tp.fc1_out as u32, chunk as u32, 1],
                [256, 1, 1],
                &mut a1,
            )?;
            let mut a2 = TtsOpArgs {
                b0: self.bufs.ptr(self.tp.tp_mid),
                b1: self.bufs.ptr(self.tp.fc2_w),
                b2: self.bufs.ptr(self.tp.fc2_b),
                b3: self.bufs.ptr(self.tp.tp_out),
                a0: self.tp.fc1_out as u32,
                a1: h as u32,
                a2: chunk as u32,
                a3: 0,
                ..Default::default()
            };
            r.launch("tts_gemm_f32", [h as u32, chunk as u32, 1], [256, 1, 1], &mut a2)?;
            self.stream.synchronize()?;
            self.bufs.read_f32(self.tp.tp_out, 0, &mut out[pos * h..(pos + chunk) * h])?;
            pos += chunk;
        }
        Ok(out)
    }

    pub fn build_prefill(
        &self,
        chat_ids: &[u32],
        instruct_ids: Option<&[u32]>,
        language: &str,
        preset_speaker: Option<&str>,
        xvec_speaker: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        ensure!(
            chat_ids.len() >= 8,
            "chat token sequence too short ({} < 8); expected <|im_start|>assistant\\n...<|im_end|>\\n<|im_start|>assistant\\n",
            chat_ids.len()
        );
        let h = self.cfg.talker.hidden_size;
        let tc = &self.cfg.talker;
        let body_end = chat_ids.len() - 5;
        let text_proj = self.project_text_ids(&chat_ids[..body_end])?;
        let tts_bos = &self.tts_bos;
        let tts_eos = &self.tts_eos;
        let tts_pad = &self.tts_pad;
        let spk_owned: Option<Vec<f32>>;
        let speaker_vec: Option<&[f32]> = if let Some(xv) = xvec_speaker {
            ensure!(xv.len() == h, "speaker embedding len {} != talker hidden {h}", xv.len());
            Some(xv)
        } else if let Some(name) = preset_speaker {
            let sid = tc
                .speaker_id(name)
                .ok_or_else(|| anyhow::anyhow!("unknown preset speaker '{name}'"))?;
            spk_owned = Some(self.talker_codec_embed_row(sid).to_vec());
            spk_owned.as_deref()
        } else {
            None
        };
        let lang_id = tc.resolve_language_id(language, preset_speaker);
        let codec_prefix: Vec<u32> = if let Some(lid) = lang_id {
            vec![tc.codec_think_id, tc.codec_think_bos_id, lid, tc.codec_think_eos_id]
        } else {
            vec![tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]
        };
        let codec_pad_emb = self.talker_codec_embed_row(tc.codec_pad_id);
        let codec_bos_emb = self.talker_codec_embed_row(tc.codec_bos_id);
        let mut codec_seq: Vec<f32> = Vec::with_capacity((codec_prefix.len() + 3) * h);
        for cid in &codec_prefix {
            codec_seq.extend_from_slice(self.talker_codec_embed_row(*cid));
        }
        if let Some(sv) = speaker_vec {
            codec_seq.extend_from_slice(sv);
        }
        codec_seq.extend_from_slice(codec_pad_emb);
        codec_seq.extend_from_slice(codec_bos_emb);
        let codec_len = codec_seq.len() / h;

        let mut out = Vec::new();
        if let Some(ins_ids) = instruct_ids {
            if !ins_ids.is_empty() {
                out.extend_from_slice(&self.project_text_ids(ins_ids)?);
            }
        }
        out.extend_from_slice(&text_proj[0..3 * h]);
        let pad_count = codec_len - 2;
        for i in 0..pad_count {
            let c_row = &codec_seq[i * h..(i + 1) * h];
            for d in 0..h {
                out.push(tts_pad[d] + c_row[d]);
            }
        }
        {
            let c_row = &codec_seq[pad_count * h..(pad_count + 1) * h];
            for d in 0..h {
                out.push(tts_bos[d] + c_row[d]);
            }
        }
        for t in 3..body_end {
            let t_row = &text_proj[t * h..(t + 1) * h];
            for d in 0..h {
                out.push(t_row[d] + codec_pad_emb[d]);
            }
        }
        for d in 0..h {
            out.push(tts_eos[d] + codec_pad_emb[d]);
        }
        for d in 0..h {
            out.push(tts_pad[d] + codec_bos_emb[d]);
        }
        let seq_len = out.len() / h;
        Ok((out, tts_pad.clone(), seq_len))
    }

    /// Incrementally synthesize 24 kHz mono `f32` PCM chunks.
    pub fn synthesize_stream<F>(
        &mut self,
        req: &Qwen3TtsRequest<'_>,
        mut on_chunk: F,
    ) -> Result<TtsTiming>
    where
        F: FnMut(&[f32]) -> Result<bool>,
    {
        ensure!(req.max_tokens > 0, "max_tokens must be > 0");
        let chunk_frames = req.streaming_chunk_frames.clamp(1, self.voc.max_chunk);
        let t_start = Instant::now();
        let mut ttfa_ms = 0.0f64;
        let mut first_emitted = false;
        let mut talker_ms = 0.0f64;
        let mut predictor_ms = 0.0f64;
        let mut vocoder_ms = 0.0f64;
        let mut total_frames = 0usize;
        let mut stop_reason = StopReason::MaxTokens;

        self.reset_vocoder_state();
        if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
            return Ok(TtsTiming {
                ttfa_ms: 0.0,
                prep_ms: 0.0,
                prefill_ms: 0.0,
                talker_ms: 0.0,
                predictor_ms: 0.0,
                vocoder_ms: 0.0,
                total_ms: t_start.elapsed().as_secs_f64() * 1e3,
                prefix_cache_hit_tokens: 0,
                frames: 0,
                sample_rate: self.cfg.sample_rate,
                stop_reason: reason,
                eos_hit: false,
            });
        }

        let expected_len = expected_prefill_len(
            &self.cfg,
            req.chat_ids.len(),
            req.instruct_ids.map_or(0, |s| s.len()),
            req.language,
            req.preset_speaker,
            req.xvec_speaker.is_some(),
        )?;
        ensure!(
            expected_len + req.max_tokens <= MAX_TALKER_POS,
            "prompt ({expected_len}) + max_tokens ({}) exceeds TTS context limit ({MAX_TALKER_POS})",
            req.max_tokens
        );

        let t_prep = Instant::now();
        let (prefill, tts_pad, prefill_len) = self.build_prefill(
            req.chat_ids,
            req.instruct_ids,
            req.language,
            req.preset_speaker,
            req.xvec_speaker,
        )?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        ensure!(
            prefill_len + req.max_tokens <= MAX_TALKER_POS,
            "prompt ({prefill_len}) + max_tokens ({}) exceeds TTS context limit ({MAX_TALKER_POS})",
            req.max_tokens
        );

        let h = self.cfg.talker.hidden_size;
        let tc = self.cfg.talker.clone();
        let eos_id = tc.codec_eos_token_id;
        let cp_vocab = tc.code_predictor_config.vocab_size;
        let mut rng = TtsRng::new(req.seed);
        let mut history_c0: Vec<u32> = Vec::with_capacity(req.max_tokens);
        let mut pending: Vec<Vec<u32>> = Vec::with_capacity(chunk_frames);

        // Speaker + language KV prefix cache (when no instruct prefix).
        let can_cache_prefix = req.instruct_ids.is_none_or(|s| s.is_empty()) && req.chat_ids.len() >= 3;
        let prefix_info: Option<(TalkerPrefixKey, usize)> = if can_cache_prefix {
            let lang_id = tc.resolve_language_id(req.language, req.preset_speaker);
            let speaker = if let Some(xv) = req.xvec_speaker {
                Some(xv.to_vec())
            } else if let Some(name) = req.preset_speaker {
                tc.speaker_id(name)
                    .map(|sid| self.talker_codec_embed_row(sid).to_vec())
            } else {
                None
            };
            let codec_prefix_len = if lang_id.is_some() { 4 } else { 3 };
            let prefix_len = 3 + codec_prefix_len + usize::from(speaker.is_some()) + 1;
            let key = TalkerPrefixKey {
                header_ids: [req.chat_ids[0], req.chat_ids[1], req.chat_ids[2]],
                lang_id,
                speaker,
            };
            Some((key, prefix_len))
        } else {
            None
        };
        let mut prefix_cache_hit_tokens = 0usize;
        let start_pos = match (&prefix_info, self.prefix_cache.borrow().as_ref()) {
            (Some((key, p_len)), Some((cached_key, cached_len)))
                if *cached_len == *p_len && *p_len < prefill_len && cached_key.matches(key) =>
            {
                prefix_cache_hit_tokens = *p_len;
                *p_len
            }
            _ => 0,
        };
        if start_pos == 0 {
            self.prefix_cache.borrow_mut().take();
        }

        // Batched Talker prefill.
        let tp0 = Instant::now();
        let (mut last_logits, mut last_hidden) = self.talker_prefill_from(&prefill, prefill_len, start_pos)?;
        if start_pos == 0 {
            if let Some((key, p_len)) = prefix_info {
                if p_len < prefill_len {
                    *self.prefix_cache.borrow_mut() = Some((key, p_len));
                }
            }
        }
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;
        talker_ms += prefill_ms;
        let mut pos = prefill_len;

        for step in 0..req.max_tokens {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }
            apply_talker_masks(
                &mut last_logits,
                eos_id,
                &history_c0,
                req.sampling.repetition_penalty,
                req.sampling.repetition_window,
            );
            let c0 = sample_logits(&last_logits, &req.sampling, &mut rng);
            if c0 == eos_id {
                stop_reason = StopReason::Eos;
                break;
            }
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }

            let tp = Instant::now();
            let c0_emb = self.talker_codec_embed_row(c0).to_vec();
            let codes = self.predict_frame(c0, &last_hidden, &c0_emb, &req.sampling, &mut rng)?;
            predictor_ms += tp.elapsed().as_secs_f64() * 1e3;

            history_c0.push(c0);
            pending.push(codes.clone());
            total_frames += 1;

            if pending.len() >= chunk_frames {
                if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                    stop_reason = reason;
                    break;
                }
                let tv = Instant::now();
                let wav = self.vocoder_step(&pending)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                pending.clear();
                if !first_emitted {
                    ttfa_ms = t_start.elapsed().as_secs_f64() * 1e3;
                    first_emitted = true;
                }
                if !on_chunk(&wav)? {
                    stop_reason = StopReason::ConsumerClosed;
                    break;
                }
            }

            if step + 1 < req.max_tokens {
                let tt = Instant::now();
                let fast_next = self.cp_graph.is_some()
                    && self.talker_graph.is_some()
                    && (req.sampling.temperature <= 0.0
                        || !req.sampling.temperature.is_finite()
                        || (1..=64).contains(&req.sampling.top_k));
                if fast_next {
                    // The Code Predictor graph already wrote the next Talker input embedding to `t_x`.
                    let (lg, hd) = self.talker_decode_step(pos)?;
                    last_logits = lg;
                    last_hidden = hd;
                } else {
                    // Next Talker input: tts_pad + codec_embed(c0) + sum(cp codec_embed[i](c_{i+1}))
                    let mut next_emb = tts_pad.clone();
                    for d in 0..h {
                        next_emb[d] += c0_emb[d];
                    }
                    let mut row = vec![0.0f32; tc.hidden_size];
                    for (i, &c) in codes[1..].iter().enumerate() {
                        let off = (i * cp_vocab + c as usize) * h;
                        self.bufs.read_f32(self.cp_emb_gpu, off, &mut row)?;
                        for d in 0..h {
                            next_emb[d] += row[d];
                        }
                    }
                    self.bufs.write_f32(self.t_x, 0, &next_emb)?;
                    let (lg, hd) = self.talker_forward(1, pos)?;
                    last_logits = lg;
                    last_hidden = hd;
                }
                talker_ms += tt.elapsed().as_secs_f64() * 1e3;
                pos += 1;
            }
        }

        // Flush remaining partial chunk only on clean EOS completion.
        if stop_reason == StopReason::Eos && !pending.is_empty() {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
            } else {
                let tv = Instant::now();
                let wav = self.vocoder_step(&pending)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                pending.clear();
                if !first_emitted {
                    ttfa_ms = t_start.elapsed().as_secs_f64() * 1e3;
                }
                if !on_chunk(&wav)? {
                    stop_reason = StopReason::ConsumerClosed;
                }
            }
        }

        self.reset_vocoder_state();
        Ok(TtsTiming {
            ttfa_ms,
            prep_ms,
            prefill_ms,
            talker_ms,
            predictor_ms,
            vocoder_ms,
            total_ms: t_start.elapsed().as_secs_f64() * 1e3,
            prefix_cache_hit_tokens,
            frames: total_frames,
            sample_rate: self.cfg.sample_rate,
            eos_hit: stop_reason == StopReason::Eos,
            stop_reason,
        })
    }
}

fn me_sync_and_capture(mut me: Qwen3TtsCuda) -> Result<Qwen3TtsCuda> {
    me.stream.synchronize()?;
    let tg = me.capture_talker_decode_graph()?;
    let cg = if me.cfg.talker.code_predictor_config.vocab_size <= 2048 && me.cfg.talker.num_code_groups >= 2 {
        Some(me.capture_cp_graph()?)
    } else {
        None
    };
    me.talker_graph = Some(tg);
    me.cp_graph = cg;
    Ok(me)
}

// ===================== Weight upload helpers =====================

fn upload_conv(bufs: &mut Bufs, w: &model::qwen3_tts::weights::Conv1dF32, depthwise: bool) -> Result<CudaCausalConv> {
    let pad = (w.k - 1) * w.dilation;
    let w_buf = if depthwise {
        bufs.f16_from_f32(&w.weight)?
    } else {
        // Repack [out_c, in_c, k] -> [out_c, k, in_c] (matches tts_causal_conv indexing).
        let mut repacked = vec![0.0f32; w.out_c * w.k * w.in_c];
        for o in 0..w.out_c {
            for ic in 0..w.in_c {
                for ki in 0..w.k {
                    repacked[(o * w.k + ki) * w.in_c + ic] = w.weight[(o * w.in_c + ic) * w.k + ki];
                }
            }
        }
        bufs.f16_from_f32(&repacked)?
    };
    Ok(CudaCausalConv {
        w: w_buf,
        bias: bufs.f32(&w.bias)?,
        hist: bufs.zero_f32((pad * w.in_c).max(1))?,
        hist_tmp: bufs.zero_f32((pad * w.in_c).max(1))?,
        in_c: w.in_c,
        out_c: w.out_c,
        k: w.k,
        dilation: w.dilation,
        pad,
        depthwise,
    })
}

fn upload_conv_t(bufs: &mut Bufs, w: &model::qwen3_tts::weights::ConvT1dF32) -> Result<CudaConvT> {
    let trim_right = w.k.saturating_sub(w.stride);
    let (carry_in, carry_out) = if trim_right > 0 {
        (
            Some(bufs.zero_f32(trim_right * w.out_c)?),
            Some(bufs.zero_f32(trim_right * w.out_c)?),
        )
    } else {
        (None, None)
    };
    // Repack [in_c, out_c, k] -> [k, out_c, in_c].
    let mut repacked = vec![0.0f32; w.k * w.out_c * w.in_c];
    for ic in 0..w.in_c {
        for o in 0..w.out_c {
            for ki in 0..w.k {
                repacked[(ki * w.out_c + o) * w.in_c + ic] = w.weight[(ic * w.out_c + o) * w.k + ki];
            }
        }
    }
    Ok(CudaConvT {
        w: bufs.f16_from_f32(&repacked)?,
        bias: bufs.f32(&w.bias)?,
        carry_in,
        carry_out,
        in_c: w.in_c,
        out_c: w.out_c,
        stride: w.stride,
    })
}

fn upload_snake(bufs: &mut Bufs, s: &SnakeBetaParams) -> Result<CudaSnake> {
    Ok(CudaSnake {
        exp_alpha: bufs.f32(&s.exp_alpha)?,
        inv_beta: bufs.f32(&s.inv_beta)?,
        c: s.exp_alpha.len(),
    })
}

fn upload_convnext(bufs: &mut Bufs, c: &model::qwen3_tts::vocoder::ConvNeXtBlock) -> Result<CudaConvNext> {
    Ok(CudaConvNext {
        dw: upload_conv(bufs, &c.dwconv.w, true)?,
        ln_w: bufs.f32(&c.ln_weight)?,
        ln_b: bufs.f32(&c.ln_bias)?,
        pw1: GpuWeight::from_linear_f16(bufs, &c.pwconv1)?,
        pw2: GpuWeight::from_linear_f16(bufs, &c.pwconv2)?,
        gamma: bufs.f32(&c.gamma)?,
        dim: c.dim,
    })
}

fn upload_res_unit(bufs: &mut Bufs, u: &model::qwen3_tts::vocoder::DecoderResidualUnit) -> Result<CudaResUnit> {
    Ok(CudaResUnit {
        act1: upload_snake(bufs, &u.act1)?,
        conv1: upload_conv(bufs, &u.conv1.w, false)?,
        act2: upload_snake(bufs, &u.act2)?,
        conv2: upload_conv(bufs, &u.conv2.w, false)?,
        dim: u.dim,
    })
}

fn upload_decoder_block(bufs: &mut Bufs, b: &DecoderBlock) -> Result<CudaDecoderBlock> {
    Ok(CudaDecoderBlock {
        snake: upload_snake(bufs, &b.snake)?,
        up: upload_conv_t(bufs, &b.upsample.w)?,
        units: [
            upload_res_unit(bufs, &b.units[0])?,
            upload_res_unit(bufs, &b.units[1])?,
            upload_res_unit(bufs, &b.units[2])?,
        ],
        in_dim: b.in_dim,
    })
}
