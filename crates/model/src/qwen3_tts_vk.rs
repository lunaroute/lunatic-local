//! Native Linux Vulkan inference engine for Qwen3-TTS-12Hz (`0.6B`/`1.7B`, `Base` X-vector
//! + `CustomVoice`), targeting 32-lane Vulkan subgroups (AMD RDNA 3/3.5 Wave32, Intel Arc Xe2/Xe3 forced SIMD32 via ANV).
//!
//! This is a direct port of the Apple Silicon Metal engine (`qwen3_tts_gpu.rs` / `qwen3_tts.metal`):
//!   - CPU FP32 ECAPA-TDNN speaker encoder runs once per voice enrollment.
//!   - Talker LM (28L), Code Predictor (5L) and the 12 Hz streaming vocoder run on Vulkan via
//!     `crates/kernels/src/tts.rs` (`tts_ops.comp`, 32-lane subgroups).
//!   - Static shapes live in push constants; dynamic per-step values live in a `FrameState`
//!     GPU buffer so recorded command buffers replay across decode steps.
//!   - Packed F16 / Q8_0 Talker + Predictor weights are cached in `.lunatic-tts-<quant>-v1.ttsc`
//!     (shared with the Metal and CUDA engines).

#![cfg(all(feature = "vulkan", not(target_os = "macos")))]

use crate::cohere_asr::quantize_q8_0_rows;
use crate::qwen3_tts::config::{Qwen3TtsConfig, TtsModelType};
use crate::qwen3_tts::sampling::{apply_talker_masks, sample_logits, TtsRng, TtsSampleParams};
use crate::qwen3_tts::speaker::SpeakerEncoder;
use crate::qwen3_tts::stream::{check_abort, StopReason, TtsTiming};
use crate::qwen3_tts::vocoder::{DecoderBlock, SplitRvq, VocoderDecoder};
use crate::qwen3_tts::weights::{
    load_f32_1d, load_f32_2d, open_validated_roots, LinearF32, SnakeBetaParams,
};
use crate::qwen3_tts::{expected_prefill_len, Qwen3TtsRequest, TtsQuant, MAX_TALKER_POS};
use crate::qwen3_tts_audio::mel_spectrogram_24k;
use crate::tts_cache::TtsCache;
use anyhow::{ensure, Result};
use half::f16;
use kernels::tts::{
    pipe_tts_op, tts_supported, TTS_OP_ATTN, TTS_OP_CAUSAL_CONV, TTS_OP_CLAMP, TTS_OP_CONV_TILED, TTS_OP_TALKER_SAMPLER, TTS_OP_FRAME_ADVANCE,
    TTS_OP_CONVT, TTS_OP_CONVT_OA, TTS_OP_CONVT_OA_TILED, TTS_OP_CONVT_TILED, TTS_OP_COPY_LAST_ROW,
    TTS_OP_DW_CONV, TTS_OP_EMBED_GATHER, TTS_OP_F16_LINEAR, TTS_OP_GELU, TTS_OP_HIST_TAIL,
    TTS_OP_LAYERNORM, TTS_OP_NEXT_EMBED, TTS_OP_Q8_LINEAR, TTS_OP_QK_NORM_ROPE_KV, TTS_OP_RES_ADD,
    TTS_OP_RES_ADD_RMSNORM, TTS_OP_RMSNORM, TTS_OP_ROPE_ATTN_FUSED, TTS_OP_RVQ_GATHER, TTS_OP_RVQ_PROJ,
    TTS_OP_SAMPLER,
    TTS_OP_SNAKE, TTS_OP_SWA_SNAPSHOT, TTS_OP_SWIGLU, TTS_OP_TEXT_GEMM,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

const MAX_CP_POS: usize = 16;
const PREFILL_CHUNK: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SampleCfg {
    inv_temp: f32,
    top_k: u32,
    top_p: f32,
    vocab: u32,
    greedy: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const _: () = assert!(std::mem::size_of::<SampleCfg>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FrameState {
    pos: u32,
    seq_len: u32,
    hist_len: u32,
    tok_id: u32,
    dst_off: u32,
    flags: u32,
    f_scale: f32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<FrameState>() == 32);

/// Push-constant block layout matching `tts_ops.comp`.
#[derive(Clone, Copy, Default)]
struct Pc {
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    n4: u32,
    n5: u32,
    f0: f32,
    f1: f32,
}

impl Pc {
    fn bytes(&self) -> Vec<u8> {
        kernels::tts::tts_push(
            self.n0, self.n1, self.n2, self.n3, self.n4, self.n5, self.f0, self.f1,
        )
    }
}

#[inline]
fn bytes_of<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

fn alloc_f32(gpu: &Gpu, data: &[f32]) -> Result<Buf> {
    let bytes = (data.len().max(1) * 4) as u64;
    let buf = gpu.alloc(bytes)?;
    if !data.is_empty() {
        gpu.write_buf(&buf, bytemuck::cast_slice(data))?;
    }
    Ok(buf)
}

fn alloc_f16_from_f32(gpu: &Gpu, data: &[f32]) -> Result<Buf> {
    let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let bytes = (bits.len().max(1) * 2) as u64;
    let buf = gpu.alloc(bytes)?;
    if !bits.is_empty() {
        gpu.write_buf(&buf, bytemuck::cast_slice(&bits))?;
    }
    Ok(buf)
}

fn alloc_zero_f32(gpu: &Gpu, count: usize) -> Result<Buf> {
    let bytes = (count.max(1) * 4) as u64;
    let buf = gpu.alloc(bytes)?;
    zero_buf(gpu, &buf)?;
    Ok(buf)
}

fn alloc_zero_f16(gpu: &Gpu, count: usize) -> Result<Buf> {
    let bytes = (count.max(1) * 2) as u64;
    let buf = gpu.alloc(bytes)?;
    zero_buf(gpu, &buf)?;
    Ok(buf)
}

fn zero_buf(gpu: &Gpu, buf: &Buf) -> Result<()> {
    let chunk = 65536usize;
    let zeros = vec![0u8; chunk.min(buf.size.max(1) as usize)];
    let mut off = 0u64;
    while off < buf.size {
        let len = (buf.size - off).min(chunk as u64) as usize;
        gpu.write_buf_at(buf, off, &zeros[..len])?;
        off += len as u64;
    }
    Ok(())
}

fn read_f32(gpu: &Gpu, buf: &Buf, out: &mut [f32]) -> Result<()> {
    gpu.read_buf(buf, bytemuck::cast_slice_mut(out))
}

fn read_f32_at(gpu: &Gpu, buf: &Buf, elem_off: usize, dst: &mut [f32]) -> Result<()> {
    gpu.read_buf_at(buf, (elem_off * 4) as u64, bytemuck::cast_slice_mut(dst))
}

fn read_u32(gpu: &Gpu, buf: &Buf, out: &mut [u32]) -> Result<()> {
    gpu.read_buf(buf, bytemuck::cast_slice_mut(out))
}

fn read_u32_at(gpu: &Gpu, buf: &Buf, elem_off: usize, dst: &mut [u32]) -> Result<()> {
    gpu.read_buf_at(buf, (elem_off * 4) as u64, bytemuck::cast_slice_mut(dst))
}

fn write_f32(gpu: &Gpu, buf: &Buf, data: &[f32]) -> Result<()> {
    gpu.write_buf(buf, bytemuck::cast_slice(data))
}

fn write_f32_at(gpu: &Gpu, buf: &Buf, elem_off: usize, data: &[f32]) -> Result<()> {
    gpu.write_buf_at(buf, (elem_off * 4) as u64, bytemuck::cast_slice(data))
}

fn write_u32(gpu: &Gpu, buf: &Buf, data: &[u32]) -> Result<()> {
    gpu.write_buf(buf, bytemuck::cast_slice(data))
}

fn write_state(gpu: &Gpu, buf: &Buf, s: &FrameState) -> Result<()> {
    gpu.write_buf(buf, bytes_of(s))
}

/// Compile every Qwen3-TTS op pipeline once (diagnostic / shader-coverage check).
pub fn compile_all_ops(gpu: &Gpu) -> Result<()> {
    let dummy = gpu.alloc(16)?;
    for op in 0..=30u32 {
        let wg = match op {
            TTS_OP_F16_LINEAR | TTS_OP_Q8_LINEAR | TTS_OP_SWIGLU | TTS_OP_SAMPLER
            | TTS_OP_TEXT_GEMM | TTS_OP_NEXT_EMBED | TTS_OP_COPY_LAST_ROW => 256,
            TTS_OP_CONV_TILED => 512,
            TTS_OP_CONVT_OA_TILED | TTS_OP_CONVT_TILED => 256,
            TTS_OP_RMSNORM | TTS_OP_RVQ_PROJ | TTS_OP_CAUSAL_CONV | TTS_OP_LAYERNORM
            | TTS_OP_CONVT | TTS_OP_CONVT_OA | TTS_OP_RES_ADD_RMSNORM => 128,
            TTS_OP_QK_NORM_ROPE_KV | TTS_OP_ATTN => 32,
            TTS_OP_RVQ_GATHER | TTS_OP_DW_CONV => 64,
            _ => 256,
        };
        let _ = compile_op(gpu, &dummy, op, &[], None, wg)?;
    }
    Ok(())
}

/// Compile one TTS op pipeline binding the 8 storage slots (unused slots get `dummy`).
fn compile_op(
    gpu: &Gpu,
    dummy: &Buf,
    op: u32,
    bufs: &[&Buf],
    state: Option<&Buf>,
    wg: u32,
) -> Result<Pipe> {
    ensure!(bufs.len() <= 7, "tts op {op} has too many buffers ({})", bufs.len());
    let mut slots: Vec<&Buf> = Vec::with_capacity(8);
    slots.extend_from_slice(bufs);
    while slots.len() < 7 {
        slots.push(dummy);
    }
    slots.push(state.unwrap_or(dummy));
    pipe_tts_op(
        gpu,
        op,
        wg,
        [slots[0], slots[1], slots[2], slots[3], slots[4], slots[5], slots[6], slots[7]],
    )
}

/// GPU weight representation for a linear layer (either F16 or Q8_0).
enum GpuWeight {
    F16 {
        w: Buf,
        bias: Buf,
        has_bias: bool,
        in_dim: usize,
        out_dim: usize,
    },
    Q8 {
        codes: Buf,
        scales: Buf,
        bias: Buf,
        has_bias: bool,
        in_dim: usize,
        out_dim: usize,
    },
}

impl GpuWeight {
    #[allow(clippy::too_many_arguments)]
    fn from_linear_cached(
        gpu: &Gpu,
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
        if use_q8 {
            let codes_len = out_dim * in_dim;
            let scales_bytes = out_dim * (in_dim / 32) * 2;
            if let Some((c, s)) = cache.get(key.as_bytes(), codes_len, scales_bytes) {
                let bias_buf = if has_bias {
                    alloc_f32(gpu, &load_bias()?)?
                } else {
                    alloc_zero_f32(gpu, 1)?
                };
                let cb = gpu.alloc(codes_len as u64)?;
                let sb = gpu.alloc(scales_bytes as u64)?;
                gpu.write_buf(&cb, c)?;
                gpu.write_buf(&sb, s)?;
                return Ok(Self::Q8 {
                    codes: cb,
                    scales: sb,
                    bias: bias_buf,
                    has_bias,
                    in_dim,
                    out_dim,
                });
            }
            let lin = load_linear()?;
            let bias_buf = match &lin.bias {
                Some(b) => alloc_f32(gpu, b)?,
                None => alloc_zero_f32(gpu, 1)?,
            };
            let (c_vec, s_vec) = quantize_q8_0_rows(&lin.weight, lin.out_dim, lin.in_dim);
            let s_bytes: &[u8] = bytemuck::cast_slice(&s_vec);
            cache.put(key.as_bytes(), &c_vec, s_bytes);
            let cb = gpu.alloc(c_vec.len() as u64)?;
            let sb = gpu.alloc(s_bytes.len() as u64)?;
            gpu.write_buf(&cb, &c_vec)?;
            gpu.write_buf(&sb, s_bytes)?;
            Ok(Self::Q8 {
                codes: cb,
                scales: sb,
                bias: bias_buf,
                has_bias: lin.bias.is_some(),
                in_dim: lin.in_dim,
                out_dim: lin.out_dim,
            })
        } else {
            let w_bytes_len = out_dim * in_dim * 2;
            if let Some((wb, _)) = cache.get(key.as_bytes(), w_bytes_len, 0) {
                let bias_buf = if has_bias {
                    alloc_f32(gpu, &load_bias()?)?
                } else {
                    alloc_zero_f32(gpu, 1)?
                };
                let b = gpu.alloc(w_bytes_len as u64)?;
                gpu.write_buf(&b, wb)?;
                return Ok(Self::F16 {
                    w: b,
                    bias: bias_buf,
                    has_bias,
                    in_dim,
                    out_dim,
                });
            }
            let lin = load_linear()?;
            let bias_buf = match &lin.bias {
                Some(b) => alloc_f32(gpu, b)?,
                None => alloc_zero_f32(gpu, 1)?,
            };
            let bits: Vec<u16> = lin.weight.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let wb: &[u8] = bytemuck::cast_slice(&bits);
            cache.put(key.as_bytes(), wb, &[]);
            let b = gpu.alloc(wb.len() as u64)?;
            gpu.write_buf(&b, wb)?;
            Ok(Self::F16 {
                w: b,
                bias: bias_buf,
                has_bias: lin.bias.is_some(),
                in_dim: lin.in_dim,
                out_dim: lin.out_dim,
            })
        }
    }

    fn from_concat_cached(
        gpu: &Gpu,
        cache: &mut TtsCache,
        parts: &[(&str, usize, &dyn Fn() -> Result<LinearF32>)],
        in_dim: usize,
        quant: TtsQuant,
    ) -> Result<Self> {
        let total_out: usize = parts.iter().map(|(_, od, _)| *od).sum();
        let bias_buf = alloc_zero_f32(gpu, 1)?;
        let use_q8 = quant == TtsQuant::Q8_0 && in_dim.is_multiple_of(32);
        if use_q8 {
            let nb = in_dim / 32;
            let codes_total = total_out * in_dim;
            let scales_total_bytes = total_out * nb * 2;
            let cb = gpu.alloc(codes_total as u64)?;
            let sb = gpu.alloc(scales_total_bytes as u64)?;
            let mut row_off = 0usize;
            for (key, out_dim, loader) in parts {
                let c_len = out_dim * in_dim;
                let s_bytes_len = out_dim * nb * 2;
                let c_off = (row_off * in_dim) as u64;
                let s_off = (row_off * nb * 2) as u64;
                if let Some((c, s)) = cache.get(key.as_bytes(), c_len, s_bytes_len) {
                    gpu.write_buf_at(&cb, c_off, c)?;
                    gpu.write_buf_at(&sb, s_off, s)?;
                } else {
                    let lin = loader()?;
                    let (c_vec, s_vec) = quantize_q8_0_rows(&lin.weight, lin.out_dim, lin.in_dim);
                    let s_bytes: &[u8] = bytemuck::cast_slice(&s_vec);
                    cache.put(key.as_bytes(), &c_vec, s_bytes);
                    gpu.write_buf_at(&cb, c_off, &c_vec)?;
                    gpu.write_buf_at(&sb, s_off, s_bytes)?;
                }
                row_off += out_dim;
            }
            Ok(Self::Q8 {
                codes: cb,
                scales: sb,
                bias: bias_buf,
                has_bias: false,
                in_dim,
                out_dim: total_out,
            })
        } else {
            let w_total_bytes = total_out * in_dim * 2;
            let wb = gpu.alloc(w_total_bytes as u64)?;
            let mut row_off = 0usize;
            for (key, out_dim, loader) in parts {
                let w_bytes_len = out_dim * in_dim * 2;
                let w_off = (row_off * in_dim * 2) as u64;
                if let Some((bytes, _)) = cache.get(key.as_bytes(), w_bytes_len, 0) {
                    gpu.write_buf_at(&wb, w_off, bytes)?;
                } else {
                    let lin = loader()?;
                    let bits: Vec<u16> =
                        lin.weight.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    let bytes: &[u8] = bytemuck::cast_slice(&bits);
                    cache.put(key.as_bytes(), bytes, &[]);
                    gpu.write_buf_at(&wb, w_off, bytes)?;
                }
                row_off += out_dim;
            }
            Ok(Self::F16 {
                w: wb,
                bias: bias_buf,
                has_bias: false,
                in_dim,
                out_dim: total_out,
            })
        }
    }

    fn from_concat_f16(gpu: &Gpu, parts: &[&LinearF32]) -> Result<Self> {
        let in_dim = parts[0].in_dim;
        let total_out: usize = parts.iter().map(|p| p.out_dim).sum();
        let mut merged = Vec::with_capacity(total_out * in_dim);
        for p in parts {
            merged.extend_from_slice(&p.weight);
        }
        let bias_buf = alloc_zero_f32(gpu, 1)?;
        let w = alloc_f16_from_f32(gpu, &merged)?;
        Ok(Self::F16 {
            w,
            bias: bias_buf,
            has_bias: false,
            in_dim,
            out_dim: total_out,
        })
    }

    fn from_linear_f16(gpu: &Gpu, lin: &LinearF32) -> Result<Self> {
        let has_bias = lin.bias.is_some();
        let bias_buf = match &lin.bias {
            Some(b) => alloc_f32(gpu, b)?,
            None => alloc_zero_f32(gpu, 1)?,
        };
        let w = alloc_f16_from_f32(gpu, &lin.weight)?;
        Ok(Self::F16 {
            w,
            bias: bias_buf,
            has_bias,
            in_dim: lin.in_dim,
            out_dim: lin.out_dim,
        })
    }

    /// Compile a linear pipeline with a static row count and return `(pipe, push, gx, gy)`.
    fn record(
        &self,
        gpu: &Gpu,
        dummy: &Buf,
        x: &Buf,
        out: &Buf,
        m_rows: usize,
    ) -> Result<(Pipe, Vec<u8>, u32, u32)> {
        let gy = if m_rows == 1 { 1u32 } else { m_rows.div_ceil(16) as u32 };
        self.record_common(gpu, dummy, x, out, m_rows as u32, gy, None)
    }

    /// Compile a linear pipeline whose row count comes from `FrameState.seq_len` at run time.
    fn record_dyn(
        &self,
        gpu: &Gpu,
        dummy: &Buf,
        x: &Buf,
        out: &Buf,
        state: &Buf,
        max_m: usize,
    ) -> Result<(Pipe, Vec<u8>, u32, u32)> {
        let gy = max_m.div_ceil(16) as u32;
        self.record_common(gpu, dummy, x, out, 0xFFFF_FFFFu32, gy.max(1), Some(state))
    }

    fn record_common(
        &self,
        gpu: &Gpu,
        dummy: &Buf,
        x: &Buf,
        out: &Buf,
        m_rows: u32,
        gy: u32,
        state: Option<&Buf>,
    ) -> Result<(Pipe, Vec<u8>, u32, u32)> {
        let (gx, pc, pipe) = match self {
            Self::F16 { w, bias, has_bias, in_dim, out_dim } => {
                let gx = (*out_dim).div_ceil(8) as u32;
                let pipe = compile_op(
                    gpu,
                    dummy,
                    TTS_OP_F16_LINEAR,
                    &[x, w, bias, out],
                    state,
                    256,
                )?;
                (
                    gx,
                    Pc {
                        n0: *in_dim as u32,
                        n1: *out_dim as u32,
                        n2: m_rows,
                        n3: u32::from(*has_bias),
                        ..Default::default()
                    },
                    pipe,
                )
            }
            Self::Q8 { codes, scales, bias, has_bias, in_dim, out_dim } => {
                let gx = (*out_dim).div_ceil(8) as u32;
                let pipe = compile_op(
                    gpu,
                    dummy,
                    TTS_OP_Q8_LINEAR,
                    &[x, codes, scales, bias, out],
                    state,
                    256,
                )?;
                (
                    gx,
                    Pc {
                        n0: *in_dim as u32,
                        n1: *out_dim as u32,
                        n2: m_rows,
                        n3: u32::from(*has_bias),
                        ..Default::default()
                    },
                    pipe,
                )
            }
        };
        Ok((pipe, pc.bytes(), gx, gy))
    }
}

struct GpuTransformerLayer {
    input_norm: Buf,
    post_norm: Buf,
    qkv_proj: GpuWeight,
    o_proj: GpuWeight,
    q_norm: Option<Buf>,
    k_norm: Option<Buf>,
    attn_scale: Option<Buf>,
    gu_proj: GpuWeight,
    down_proj: GpuWeight,
    mlp_scale: Option<Buf>,
    k_cache: Buf,
    v_cache: Buf,
}

struct GpuCausalConv {
    w: Buf,
    bias: Buf,
    hist: Buf,
    hist_tmp: Buf,
    in_c: usize,
    out_c: usize,
    k: usize,
    dilation: usize,
    pad: usize,
    depthwise: bool,
}

#[allow(dead_code)]
struct GpuConvT {
    w: Buf,
    bias: Buf,
    carry_in: Option<Buf>,
    carry_out: Option<Buf>,
    in_c: usize,
    out_c: usize,
    stride: usize,
    trim_right: usize,
}

struct GpuSnake {
    exp_alpha: Buf,
    inv_beta: Buf,
    c: usize,
}

struct GpuConvNeXt {
    dw: GpuCausalConv,
    ln_w: Buf,
    ln_b: Buf,
    pw1: GpuWeight,
    pw2: GpuWeight,
    gamma: Buf,
    dim: usize,
}

struct GpuResUnit {
    act1: GpuSnake,
    conv1: GpuCausalConv,
    act2: GpuSnake,
    conv2: GpuCausalConv,
    dim: usize,
}

struct GpuDecoderBlock {
    snake: GpuSnake,
    up: GpuConvT,
    units: [GpuResUnit; 3],
    in_dim: usize,
    out_dim: usize,
}

/// Exact-key cache entry for the text-independent Talker prefill prefix.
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

/// Complete native Vulkan execution engine for Qwen3-TTS-12Hz.
#[allow(dead_code)]
pub struct Qwen3TtsVulkan {
    pub cfg: Qwen3TtsConfig,
    pub quant: TtsQuant,
    dummy: Buf,
    /// CPU FP32 speaker encoder (runs once per voice enrollment).
    speaker_encoder: Option<SpeakerEncoder>,
    // Host-side embedding tables (text_embedding stored compactly as IEEE f16 bits)
    text_embedding: Vec<u16>,
    talker_codec_embedding: Vec<f32>,

    // Precomputed special token projections & GPU text_fc1/text_fc2 projection commands (OP 23)
    tts_bos_proj: Vec<f32>,
    tts_eos_proj: Vec<f32>,
    tts_pad_proj: Vec<f32>,
    tts_pad_gpu: Buf,
    tp_in: Buf,
    tp_mid: Buf,
    tp_out: Buf,
    tp_rec1: RecordedCmd,
    tp_rec4: RecordedCmd,
    tp_rec16: RecordedCmd,
    _tp_weights: Vec<Buf>,
    _tp_pipes: Vec<Pipe>,

    // Talker GPU state & recorded 28-layer decode + batched prefill commands
    talker_codec_emb_gpu: Buf,
    t_layers: Vec<GpuTransformerLayer>,
    t_norm: Buf,
    t_codec_head: GpuWeight,
    t_state: Buf,
    t_x: Buf,
    t_hidden_chunk: Buf,
    t_hidden: Buf,
    t_logits: Buf,
    /// Single-token Talker decode ending in the on-GPU C0 sampler (OP 31), which writes the
    /// sampled id to `cp_codes_out[0]`. Greedy / 1..=64 top-k requests never read logits back; the
    /// host path replays the same record and ignores that slot.
    t_decode_rec: RecordedCmd,
    /// Talker repetition-penalty id list: `[count, c0 ids...]` (<= 64).
    t_rep_list: Buf,
    t_sample_cfg: Buf,
    t_rng_u: Buf,
    t_prefill_rec: RecordedCmd,
    t_prefix_cache: std::cell::RefCell<Option<(TalkerPrefixKey, usize)>>,
    _t_scratch: Vec<Buf>,
    _t_pipes_keepalive: Vec<Pipe>,

    // Code Predictor GPU state & recorded step + 1-submit full-frame commands
    cp_small_to_mtp: Option<GpuWeight>,
    cp_layers: Vec<GpuTransformerLayer>,
    cp_norm: Buf,
    cp_lm_heads: Vec<GpuWeight>,
    cp_state: Buf,
    cp_in: Buf,
    cp_logits: Buf,
    cp_emb_packed_gpu: Buf,
    cp_states: Vec<Buf>,
    cp_codes_out: Buf,
    cp_rng_u: Buf,
    cp_sample_cfg: Buf,
    cp_full_rec: Option<RecordedCmd>,
    cp_chain_to_talker_rec: Option<RecordedCmd>,
    cp_fallback_recs: std::sync::Mutex<Vec<(RecordedCmd, Vec<Pipe>)>>,
    cp_fallback_built: std::sync::Mutex<bool>,
    _cp_scratch: Vec<Buf>,
    _cp_pipes_keepalive: Vec<Pipe>,

    // Vocoder GPU state & lazily recorded chunk commands (keyed by chunk frame count)
    voc_sem_cb: Buf,
    voc_ac_cbs: Buf,
    voc_w_sem: Buf,
    voc_b_sem: Buf,
    voc_w_ac: Buf,
    voc_b_ac: Buf,
    voc_pre_conv: Box<GpuCausalConv>,
    voc_pt_in: GpuWeight,
    voc_pt_layers: Vec<GpuTransformerLayer>,
    voc_pt_norm: Buf,
    voc_pt_out: GpuWeight,
    voc_pt_k_tmp: Buf,
    voc_pt_v_tmp: Buf,
    voc_up: Box<[(GpuConvT, GpuConvNeXt)]>,
    voc_init_conv: Box<GpuCausalConv>,
    voc_blocks: Box<[GpuDecoderBlock]>,
    voc_out_snake: GpuSnake,
    voc_out_conv: Box<GpuCausalConv>,
    voc_state: Buf,
    voc_codes: Buf,
    voc_wav_out: Buf,
    voc_max_chunk: usize,
    voc_recs: HashMap<usize, RecordedCmd>,
    voc_pipes_keepalive: Vec<Pipe>,
    _voc_scratch: Vec<Buf>,
    voc_abs_pos: usize,
    voc_hist_len: usize,
    voc_dirty: bool,
    /// Kept last so every `Buf`/`RecordedCmd` drops before the Vulkan device is destroyed.
    pub gpu: Gpu,
}

impl Qwen3TtsVulkan {
    /// Load Qwen3-TTS-12Hz onto a 32-lane Vulkan device, backed by the `.ttsc` cache.
    pub fn load(gpu: Gpu, dir: &Path, quant: TtsQuant) -> Result<Self> {
        ensure!(
            tts_supported(&gpu),
            "Qwen3-TTS Vulkan kernels require 32-lane subgroups (device subgroup size {}, range {}..{})",
            gpu.subgroup.0,
            gpu.subgroup.1,
            gpu.subgroup.2
        );
        let cfg = Qwen3TtsConfig::from_dir(dir)?;
        let (root_st, tok_st) = open_validated_roots(dir)?;
        let cache_variant = format!("{}-v1", quant.as_str());
        let mut cache = TtsCache::open(dir, &root_st, &tok_st, &cache_variant);
        let dummy = gpu.alloc(16)?;

        let speaker_encoder = match (&cfg.speaker_encoder, cfg.model_type) {
            (Some(se_cfg), TtsModelType::Base) => Some(SpeakerEncoder::load(&root_st, se_cfg)?),
            _ => None,
        };

        let tc = &cfg.talker;
        let h = tc.hidden_size;
        let th = tc.text_hidden_size;
        let inter = tc.intermediate_size;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let hd = tc.head_dim;

        let text_embedding: Vec<u16> =
            load_f32_2d(&root_st, "talker.model.text_embedding.weight", tc.text_vocab_size, th)?
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
        let talker_codec_embedding =
            load_f32_2d(&root_st, "talker.model.codec_embedding.weight", tc.vocab_size, h)?;
        let talker_codec_emb_gpu = alloc_f32(&gpu, &talker_codec_embedding)?;
        let text_fc1 = LinearF32::load(&root_st, "talker.text_projection.linear_fc1", th, th, true)?;
        let text_fc2 = LinearF32::load(&root_st, "talker.text_projection.linear_fc2", th, h, true)?;
        let proj_cpu = |id: u32| -> Result<Vec<f32>> {
            ensure!((id as usize) < tc.text_vocab_size, "token id {id} out of text vocab");
            let src = &text_embedding[(id as usize) * th..(id as usize + 1) * th];
            let row: Vec<f32> = src.iter().map(|&bits| f16::from_bits(bits).to_f32()).collect();
            let mut mid = vec![0.0f32; text_fc1.out_dim];
            text_fc1.forward_vec(&row, &mut mid);
            for v in &mut mid {
                *v = *v / (1.0 + (-*v).exp());
            }
            let mut out = vec![0.0f32; h];
            text_fc2.forward_vec(&mid, &mut out);
            Ok(out)
        };
        let tts_bos_proj = proj_cpu(cfg.tts_bos_token_id)?;
        let tts_eos_proj = proj_cpu(cfg.tts_eos_token_id)?;
        let tts_pad_proj = proj_cpu(cfg.tts_pad_token_id)?;
        let tts_pad_gpu = alloc_f32(&gpu, &tts_pad_proj)?;
        let fc1_w = alloc_f32(&gpu, &text_fc1.weight)?;
        let fc1_b = alloc_f32(&gpu, text_fc1.bias.as_deref().unwrap_or(&vec![0.0; text_fc1.out_dim]))?;
        let fc2_w = alloc_f32(&gpu, &text_fc2.weight)?;
        let fc2_b = alloc_f32(&gpu, text_fc2.bias.as_deref().unwrap_or(&vec![0.0; text_fc2.out_dim]))?;
        let tp_in = alloc_zero_f32(&gpu, PREFILL_CHUNK * th)?;
        let tp_mid = alloc_zero_f32(&gpu, PREFILL_CHUNK * text_fc1.out_dim)?;
        let tp_out = gpu.alloc((PREFILL_CHUNK * h * 4) as u64)?;
        zero_buf(&gpu, &tp_out)?;
        let tp_fc1_out = text_fc1.out_dim;
        drop(text_fc1);
        drop(text_fc2);

        // Load Talker layers onto GPU (lazy: safetensors weights only read on .ttsc cache miss!)
        let mut t_layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = format!("talker.model.layers.{i}");
            let load_lin = |suffix: &str, id: usize, od: usize| {
                let name = format!("{p}.self_attn.{suffix}");
                LinearF32::load(&root_st, &name, id, od, false)
            };
            let load_mlp = |suffix: &str, id: usize, od: usize| {
                let name = format!("{p}.mlp.{suffix}");
                LinearF32::load(&root_st, &name, id, od, false)
            };
            let no_bias = || Ok(Vec::new());
            let qk = format!("{p}.q");
            let kk = format!("{p}.k");
            let vk = format!("{p}.v");
            let gk = format!("{p}.gate");
            let uk = format!("{p}.up");
            let qkv_proj = GpuWeight::from_concat_cached(
                &gpu,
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
                &gpu,
                &mut cache,
                &[
                    (&gk, inter, &|| load_mlp("gate_proj", h, inter)),
                    (&uk, inter, &|| load_mlp("up_proj", h, inter)),
                ],
                h,
                quant,
            )?;
            t_layers.push(GpuTransformerLayer {
                input_norm: alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.input_layernorm.weight"), h)?,
                )?,
                post_norm: alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.post_attention_layernorm.weight"), h)?,
                )?,
                qkv_proj,
                o_proj: GpuWeight::from_linear_cached(
                    &gpu,
                    &mut cache,
                    &format!("{p}.o"),
                    q_dim,
                    h,
                    false,
                    || load_lin("o_proj", q_dim, h),
                    no_bias,
                    quant,
                )?,
                q_norm: Some(alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.self_attn.q_norm.weight"), hd)?,
                )?),
                k_norm: Some(alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.self_attn.k_norm.weight"), hd)?,
                )?),
                attn_scale: None,
                gu_proj,
                down_proj: GpuWeight::from_linear_cached(
                    &gpu,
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
                k_cache: alloc_zero_f16(&gpu, MAX_TALKER_POS * kv_dim)?,
                v_cache: alloc_zero_f16(&gpu, MAX_TALKER_POS * kv_dim)?,
            });
        }
        let t_norm = alloc_f32(&gpu, &load_f32_1d(&root_st, "talker.model.norm.weight", h)?)?;
        let t_codec_head = GpuWeight::from_linear_cached(
            &gpu,
            &mut cache,
            "talker.codec_head",
            h,
            tc.vocab_size,
            false,
            || LinearF32::load(&root_st, "talker.codec_head", h, tc.vocab_size, false),
            || Ok(Vec::new()),
            quant,
        )?;

        // Load Code Predictor
        let cpc = &tc.code_predictor_config;
        let ch = cpc.hidden_size;
        let c_inter = cpc.intermediate_size;
        let cq_dim = cpc.num_attention_heads * cpc.head_dim;
        let ckv_dim = cpc.num_key_value_heads * cpc.head_dim;
        let n_res = cpc.num_code_groups - 1;
        let cp_small_to_mtp = if ch != h {
            Some(GpuWeight::from_linear_cached(
                &gpu,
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
        let cp_emb_packed_gpu = gpu.alloc((n_res * cpc.vocab_size * h * 4) as u64)?;
        for i in 0..n_res {
            let tbl = load_f32_2d(
                &root_st,
                &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                cpc.vocab_size,
                h,
            )?;
            gpu.write_buf_at(
                &cp_emb_packed_gpu,
                (i * cpc.vocab_size * h * 4) as u64,
                bytemuck::cast_slice(&tbl),
            )?;
        }
        let mut cp_layers = Vec::with_capacity(cpc.num_hidden_layers);
        for i in 0..cpc.num_hidden_layers {
            let p = format!("talker.code_predictor.model.layers.{i}");
            let load_lin = |suffix: &str, id: usize, od: usize| {
                let name = format!("{p}.self_attn.{suffix}");
                LinearF32::load(&root_st, &name, id, od, false)
            };
            let load_mlp = |suffix: &str, id: usize, od: usize| {
                let name = format!("{p}.mlp.{suffix}");
                LinearF32::load(&root_st, &name, id, od, false)
            };
            let no_bias = || Ok(Vec::new());
            let qk = format!("cp.{i}.q");
            let kk = format!("cp.{i}.k");
            let vk = format!("cp.{i}.v");
            let gk = format!("cp.{i}.gate");
            let uk = format!("cp.{i}.up");
            let qkv_proj = GpuWeight::from_concat_cached(
                &gpu,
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
                &gpu,
                &mut cache,
                &[
                    (&gk, c_inter, &|| load_mlp("gate_proj", ch, c_inter)),
                    (&uk, c_inter, &|| load_mlp("up_proj", ch, c_inter)),
                ],
                ch,
                quant,
            )?;
            cp_layers.push(GpuTransformerLayer {
                input_norm: alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.input_layernorm.weight"), ch)?,
                )?,
                post_norm: alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.post_attention_layernorm.weight"), ch)?,
                )?,
                qkv_proj,
                o_proj: GpuWeight::from_linear_cached(
                    &gpu,
                    &mut cache,
                    &format!("cp.{i}.o"),
                    cq_dim,
                    ch,
                    false,
                    || load_lin("o_proj", cq_dim, ch),
                    no_bias,
                    quant,
                )?,
                q_norm: Some(alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.self_attn.q_norm.weight"), cpc.head_dim)?,
                )?),
                k_norm: Some(alloc_f32(
                    &gpu,
                    &load_f32_1d(&root_st, &format!("{p}.self_attn.k_norm.weight"), cpc.head_dim)?,
                )?),
                attn_scale: None,
                gu_proj,
                down_proj: GpuWeight::from_linear_cached(
                    &gpu,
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
                k_cache: alloc_zero_f16(&gpu, MAX_CP_POS * ckv_dim)?,
                v_cache: alloc_zero_f16(&gpu, MAX_CP_POS * ckv_dim)?,
            });
        }
        let cp_norm =
            alloc_f32(&gpu, &load_f32_1d(&root_st, "talker.code_predictor.model.norm.weight", ch)?)?;
        let mut cp_lm_heads = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let head_name = format!("talker.code_predictor.lm_head.{i}");
            cp_lm_heads.push(GpuWeight::from_linear_cached(
                &gpu,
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

        // Load Vocoder Decoder via CPU loader and upload cleanly in F16/F32
        let voc_cpu = VocoderDecoder::load(&tok_st, &cfg.vocoder)?;
        let voc_max_chunk = 16usize;
        let vc = &cfg.vocoder;
        let (voc_sem_cb, voc_ac_cbs, voc_w_sem, voc_b_sem, voc_w_ac, voc_b_ac) =
            upload_rvq(&gpu, &voc_cpu.rvq)?;
        let voc_pre_conv = Box::new(upload_conv(&gpu, &voc_cpu.pre_conv.w, false)?);
        let voc_pt_in = GpuWeight::from_linear_f16(&gpu, &voc_cpu.pt_in_proj)?;
        let pt_slot_cap = vc.sliding_window + voc_max_chunk;
        let mut voc_pt_layers = Vec::with_capacity(vc.num_hidden_layers);
        for l in &voc_cpu.pt_layers {
            voc_pt_layers.push(GpuTransformerLayer {
                input_norm: alloc_f32(&gpu, &l.input_norm)?,
                post_norm: alloc_f32(&gpu, &l.post_norm)?,
                qkv_proj: GpuWeight::from_concat_f16(&gpu, &[&l.q_proj, &l.k_proj, &l.v_proj])?,
                o_proj: GpuWeight::from_linear_f16(&gpu, &l.o_proj)?,
                q_norm: None,
                k_norm: None,
                attn_scale: Some(alloc_f32(&gpu, &l.attn_scale)?),
                gu_proj: GpuWeight::from_concat_f16(&gpu, &[&l.gate_proj, &l.up_proj])?,
                down_proj: GpuWeight::from_linear_f16(&gpu, &l.down_proj)?,
                mlp_scale: Some(alloc_f32(&gpu, &l.mlp_scale)?),
                k_cache: alloc_zero_f16(&gpu, pt_slot_cap * vc.kv_dim())?,
                v_cache: alloc_zero_f16(&gpu, pt_slot_cap * vc.kv_dim())?,
            });
        }
        let voc_pt_norm = alloc_f32(&gpu, &voc_cpu.pt_norm)?;
        let voc_pt_out = GpuWeight::from_linear_f16(&gpu, &voc_cpu.pt_out_proj)?;
        let voc_pt_k_tmp = alloc_zero_f16(&gpu, vc.sliding_window * vc.kv_dim())?;
        let voc_pt_v_tmp = alloc_zero_f16(&gpu, vc.sliding_window * vc.kv_dim())?;

        let mut voc_up = Vec::with_capacity(2);
        for up in &voc_cpu.upsample {
            voc_up.push((upload_conv_t(&gpu, &up.0.w)?, upload_convnext(&gpu, &up.1)?));
        }
        let voc_up = voc_up.into_boxed_slice();
        let voc_init_conv = Box::new(upload_conv(&gpu, &voc_cpu.init_conv.w, false)?);
        let mut voc_blocks = Vec::with_capacity(4);
        for blk in &voc_cpu.blocks {
            voc_blocks.push(upload_decoder_block(&gpu, blk)?);
        }
        let voc_blocks = voc_blocks.into_boxed_slice();
        let voc_out_snake = upload_snake(&gpu, &voc_cpu.out_snake)?;
        let voc_out_conv = Box::new(upload_conv(&gpu, &voc_cpu.out_conv.w, false)?);
        drop(voc_cpu);

        // Talker scratch
        let t_state = alloc_zero_f32(&gpu, 8)?;
        let t_x = alloc_zero_f32(&gpu, PREFILL_CHUNK * h)?;
        let t_nx = alloc_zero_f32(&gpu, PREFILL_CHUNK * h)?;
        let t_qkv = alloc_zero_f32(&gpu, PREFILL_CHUNK * (q_dim + 2 * kv_dim))?;
        let t_q = alloc_zero_f32(&gpu, PREFILL_CHUNK * q_dim)?;
        let t_ao = alloc_zero_f32(&gpu, PREFILL_CHUNK * q_dim)?;
        let t_o = alloc_zero_f32(&gpu, PREFILL_CHUNK * h)?;
        let t_gu = alloc_zero_f32(&gpu, PREFILL_CHUNK * 2 * inter)?;
        let t_swi = alloc_zero_f32(&gpu, PREFILL_CHUNK * inter)?;
        let t_down = alloc_zero_f32(&gpu, PREFILL_CHUNK * h)?;
        let t_hidden_chunk = alloc_zero_f32(&gpu, PREFILL_CHUNK * h)?;
        let t_hidden = gpu.alloc_readback((h * 4) as u64)?;
        zero_buf(&gpu, &t_hidden)?;
        let t_logits = gpu.alloc_readback((tc.vocab_size * 4) as u64)?;
        zero_buf(&gpu, &t_logits)?;

        let mut t_pipes_keepalive = Vec::new();
        let (tp_rec1, tpp1) = record_text_proj(
            &gpu, &dummy, &fc1_w, &fc1_b, &fc2_w, &fc2_b, &tp_in, &tp_mid, &tp_out, th,
            tp_fc1_out, h, 1,
        )?;
        t_pipes_keepalive.extend(tpp1);
        let (tp_rec4, tpp4) = record_text_proj(
            &gpu, &dummy, &fc1_w, &fc1_b, &fc2_w, &fc2_b, &tp_in, &tp_mid, &tp_out, th,
            tp_fc1_out, h, 4,
        )?;
        t_pipes_keepalive.extend(tpp4);
        let (tp_rec16, tpp16) = record_text_proj(
            &gpu, &dummy, &fc1_w, &fc1_b, &fc2_w, &fc2_b, &tp_in, &tp_mid, &tp_out, th,
            tp_fc1_out, h, PREFILL_CHUNK,
        )?;
        t_pipes_keepalive.extend(tpp16);
        let tp_weights = vec![fc1_w, fc1_b, fc2_w, fc2_b];

        // Sampled Talker step buffers (OP 31 tail on the single-token decode record): the C0 id lands
        // in `cp_codes_out[0]`, which the Code Predictor chain then consumes (OP 24 builds the next
        // Talker input). Allocated here so the decode record can bind them.
        let cp_codes_out = gpu.alloc_readback(((tc.num_code_groups) * 4) as u64)?;
        zero_buf(&gpu, &cp_codes_out)?;
        let t_rep_list = alloc_zero_f32(&gpu, 65)?;
        let t_sample_cfg = gpu.alloc(std::mem::size_of::<SampleCfg>() as u64)?;
        zero_buf(&gpu, &t_sample_cfg)?;
        let t_rng_u = alloc_zero_f32(&gpu, 1)?;
        let sampler_tail = TalkerSamplerTail {
            cfg: &t_sample_cfg,
            rng_u: &t_rng_u,
            out: &cp_codes_out,
            rep_list: &t_rep_list,
            eos: tc.codec_eos_token_id,
            vocab: tc.vocab_size as u32,
        };
        let (t_decode_rec, ps1b) = record_transformer_step_with_tail(
            &gpu, &dummy, &t_layers, &t_norm, &t_codec_head, &t_state, &t_x, &t_nx, &t_qkv,
            &t_q, &t_ao, &t_o, &t_gu, &t_swi, &t_down, &t_hidden_chunk, &t_hidden, &t_logits,
            1, h, tc.num_attention_heads, tc.num_key_value_heads, hd, inter, tc.rms_norm_eps,
            tc.rope_theta, 0, true, Some(sampler_tail),
        )?;
        t_pipes_keepalive.extend(ps1b);
        let (t_prefill_rec, ps16) = record_transformer_step(
            &gpu, &dummy, &t_layers, &t_norm, &t_codec_head, &t_state, &t_x, &t_nx, &t_qkv,
            &t_q, &t_ao, &t_o, &t_gu, &t_swi, &t_down, &t_hidden_chunk, &t_hidden, &t_logits,
            PREFILL_CHUNK, h, tc.num_attention_heads, tc.num_key_value_heads, hd, inter,
            tc.rms_norm_eps, tc.rope_theta, 0, true,
        )?;
        t_pipes_keepalive.extend(ps16);
        let t_scratch = vec![t_nx, t_qkv, t_q, t_ao, t_o, t_gu, t_swi, t_down];

        // Code Predictor scratch
        let cp_state = alloc_zero_f32(&gpu, 8)?;
        let cp_in = alloc_zero_f32(&gpu, 2 * h)?;
        let cp_x = alloc_zero_f32(&gpu, 2 * ch)?;
        let cp_nx = alloc_zero_f32(&gpu, 2 * ch)?;
        let cp_qkv = alloc_zero_f32(&gpu, 2 * (cq_dim + 2 * ckv_dim))?;
        let cp_q = alloc_zero_f32(&gpu, 2 * cq_dim)?;
        let cp_ao = alloc_zero_f32(&gpu, 2 * cq_dim)?;
        let cp_o = alloc_zero_f32(&gpu, 2 * ch)?;
        let cp_gu = alloc_zero_f32(&gpu, 2 * 2 * c_inter)?;
        let cp_swi = alloc_zero_f32(&gpu, 2 * c_inter)?;
        let cp_down = alloc_zero_f32(&gpu, 2 * ch)?;
        let cp_hidden = alloc_zero_f32(&gpu, 2 * ch)?;
        let cp_logits = gpu.alloc_readback((cpc.vocab_size * 4) as u64)?;
        zero_buf(&gpu, &cp_logits)?;

        let mut cp_pipes_keepalive = Vec::new();
        let mut cp_states = Vec::with_capacity(n_res);
        for step in 0..n_res {
            let sb = alloc_zero_f32(&gpu, 8)?;
            let fs = if step == 0 {
                FrameState { pos: 0, seq_len: 2, hist_len: 0, ..Default::default() }
            } else {
                FrameState {
                    pos: (step + 1) as u32,
                    seq_len: 1,
                    hist_len: (step + 1) as u32,
                    ..Default::default()
                }
            };
            write_state(&gpu, &sb, &fs)?;
            cp_states.push(sb);
        }
        let cp_rng_u = alloc_zero_f32(&gpu, n_res)?;
        let cp_sample_cfg = gpu.alloc(std::mem::size_of::<SampleCfg>() as u64)?;
        zero_buf(&gpu, &cp_sample_cfg)?;
        let (cp_full_rec, cp_chain_to_talker_rec) = if cpc.vocab_size <= 2048 {
            let (r, ps) = record_cp_full_chain(
                &gpu, &dummy, &cp_layers, &cp_norm, &cp_lm_heads, cp_small_to_mtp.as_ref(),
                &cp_emb_packed_gpu, cpc.vocab_size, &cp_states, &cp_in, &cp_x, &cp_nx, &cp_qkv,
                &cp_q, &cp_ao, &cp_o, &cp_gu, &cp_swi, &cp_down, &cp_hidden, &cp_logits,
                &cp_sample_cfg, &cp_rng_u, &cp_codes_out, None, h, ch, cpc.num_attention_heads,
                cpc.num_key_value_heads, cpc.head_dim, c_inter, cpc.rms_norm_eps, cpc.rope_theta,
            )?;
            cp_pipes_keepalive.extend(ps);
            let (rc, psc) = record_cp_full_chain(
                &gpu, &dummy, &cp_layers, &cp_norm, &cp_lm_heads, cp_small_to_mtp.as_ref(),
                &cp_emb_packed_gpu, cpc.vocab_size, &cp_states, &cp_in, &cp_x, &cp_nx, &cp_qkv,
                &cp_q, &cp_ao, &cp_o, &cp_gu, &cp_swi, &cp_down, &cp_hidden, &cp_logits,
                &cp_sample_cfg, &cp_rng_u, &cp_codes_out,
                Some((&t_hidden, &talker_codec_emb_gpu, &tts_pad_gpu, &t_x)), h, ch,
                cpc.num_attention_heads, cpc.num_key_value_heads, cpc.head_dim, c_inter,
                cpc.rms_norm_eps, cpc.rope_theta,
            )?;
            cp_pipes_keepalive.extend(psc);
            (Some(r), Some(rc))
        } else {
            (None, None)
        };
        let cp_scratch = vec![cp_x, cp_nx, cp_qkv, cp_q, cp_ao, cp_o, cp_gu, cp_swi, cp_down, cp_hidden];

        // Vocoder scratch
        let voc_state = alloc_zero_f32(&gpu, 8)?;
        let voc_codes = gpu.alloc((voc_max_chunk * vc.num_quantizers * 4) as u64)?;
        zero_buf(&gpu, &voc_codes)?;
        let t_up0 = voc_max_chunk * vc.upsampling_ratios[0];
        let t_up1 = t_up0 * vc.upsampling_ratios[1];
        let t_b0 = t_up1 * vc.upsample_rates[0];
        let t_b1 = t_b0 * vc.upsample_rates[1];
        let t_b2 = t_b1 * vc.upsample_rates[2];
        let t_b3 = t_b2 * vc.upsample_rates[3];
        let max_wav = t_b3;
        let voc_wav_out = gpu.alloc_readback((max_wav * 4) as u64)?;
        zero_buf(&gpu, &voc_wav_out)?;

        let max_elems_a = (t_b0 * (vc.decoder_dim / 2))
            .max(t_b1 * (vc.decoder_dim / 4))
            .max(t_b2 * (vc.decoder_dim / 8))
            .max(t_b3 * (vc.decoder_dim / 16))
            .max(t_up1 * vc.decoder_dim)
            .max(t_up1 * vc.latent_dim * 4)
            .max(voc_max_chunk * vc.codebook_dim.max(2 * vc.rvq_dim()));
        let voc_a = alloc_zero_f32(&gpu, max_elems_a)?;
        let voc_b = alloc_zero_f32(&gpu, max_elems_a)?;
        let voc_c = alloc_zero_f32(&gpu, max_elems_a)?;
        let voc_pt_bufs = vec![
            alloc_zero_f32(&gpu, voc_max_chunk * vc.hidden_size)?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.hidden_size)?,
            alloc_zero_f32(&gpu, voc_max_chunk * (vc.q_dim() + 2 * vc.kv_dim()))?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.q_dim())?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.q_dim())?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.hidden_size)?,
            alloc_zero_f32(&gpu, voc_max_chunk * 2 * vc.intermediate_size)?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.intermediate_size)?,
            alloc_zero_f32(&gpu, voc_max_chunk * vc.hidden_size)?,
        ];
        let mut voc_scratch = vec![voc_a, voc_b, voc_c];
        voc_scratch.extend(voc_pt_bufs);

        gpu.ensure_imports_resident("qwen3-tts")?;

        Ok(Self {
            cfg,
            quant,
            dummy,
            speaker_encoder,
            text_embedding,
            talker_codec_embedding,
            tts_bos_proj,
            tts_eos_proj,
            tts_pad_proj,
            tts_pad_gpu,
            tp_in,
            tp_mid,
            tp_out,
            tp_rec1,
            tp_rec4,
            tp_rec16,
            _tp_weights: tp_weights,
            _tp_pipes: t_pipes_keepalive,
            talker_codec_emb_gpu,
            t_layers,
            t_norm,
            t_codec_head,
            t_state,
            t_x,
            t_hidden_chunk,
            t_hidden,
            t_logits,
            t_decode_rec,
            t_rep_list,
            t_sample_cfg,
            t_rng_u,
            t_prefill_rec,
            t_prefix_cache: std::cell::RefCell::new(None),
            _t_scratch: t_scratch,
            _t_pipes_keepalive: Vec::new(),
            cp_small_to_mtp,
            cp_layers,
            cp_norm,
            cp_lm_heads,
            cp_state,
            cp_in,
            cp_logits,
            cp_emb_packed_gpu,
            cp_states,
            cp_codes_out,
            cp_rng_u,
            cp_sample_cfg,
            cp_full_rec,
            cp_chain_to_talker_rec,
            cp_fallback_recs: std::sync::Mutex::new(Vec::new()),
            cp_fallback_built: std::sync::Mutex::new(false),
            _cp_scratch: cp_scratch,
            _cp_pipes_keepalive: cp_pipes_keepalive,
            voc_sem_cb,
            voc_ac_cbs,
            voc_w_sem,
            voc_b_sem,
            voc_w_ac,
            voc_b_ac,
            voc_pre_conv,
            voc_pt_in,
            voc_pt_layers,
            voc_pt_norm,
            voc_pt_out,
            voc_pt_k_tmp,
            voc_pt_v_tmp,
            voc_up,
            voc_init_conv,
            voc_blocks,
            voc_out_snake,
            voc_out_conv,
            voc_state,
            voc_codes,
            voc_wav_out,
            voc_max_chunk,
            voc_recs: HashMap::new(),
            voc_pipes_keepalive: Vec::new(),
            _voc_scratch: voc_scratch,
            voc_abs_pos: 0,
            voc_hist_len: 0,
            voc_dirty: false,
            gpu,
        })
    }

    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.cfg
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
        let gpu = &self.gpu;
        self.voc_abs_pos = 0;
        self.voc_hist_len = 0;
        let _ = zero_buf(gpu, &self.voc_pre_conv.hist);
        let _ = zero_buf(gpu, &self.voc_pre_conv.hist_tmp);
        for l in &self.voc_pt_layers {
            let _ = zero_buf(gpu, &l.k_cache);
            let _ = zero_buf(gpu, &l.v_cache);
        }
        for (_, cnx) in &self.voc_up {
            let _ = zero_buf(gpu, &cnx.dw.hist);
            let _ = zero_buf(gpu, &cnx.dw.hist_tmp);
        }
        let _ = zero_buf(gpu, &self.voc_init_conv.hist);
        let _ = zero_buf(gpu, &self.voc_init_conv.hist_tmp);
        for blk in &self.voc_blocks {
            if let Some(c) = &blk.up.carry_in {
                let _ = zero_buf(gpu, c);
            }
            if let Some(c) = &blk.up.carry_out {
                let _ = zero_buf(gpu, c);
            }
            for u in &blk.units {
                let _ = zero_buf(gpu, &u.conv1.hist);
                let _ = zero_buf(gpu, &u.conv1.hist_tmp);
                let _ = zero_buf(gpu, &u.conv2.hist);
                let _ = zero_buf(gpu, &u.conv2.hist_tmp);
            }
        }
        let _ = zero_buf(gpu, &self.voc_out_conv.hist);
        let _ = zero_buf(gpu, &self.voc_out_conv.hist_tmp);
        self.voc_dirty = false;
    }

    /// Run one Talker token embedding at `pos` on Vulkan, returning `(logits, last_hidden)`.
    pub fn talker_step(&self, emb: &[f32], pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        self.t_prefix_cache.borrow_mut().take();
        self.talker_step_inner(emb, pos)
    }

    fn talker_step_inner(&self, emb: &[f32], pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(pos < MAX_TALKER_POS, "Talker context limit reached ({MAX_TALKER_POS})");
        write_f32(&self.gpu, &self.t_x, emb)?;
        write_state(
            &self.gpu,
            &self.t_state,
            &FrameState { pos: pos as u32, seq_len: 1, hist_len: pos as u32, ..Default::default() },
        )?;
        self.gpu.submit_recorded(&self.t_decode_rec)?;
        let mut logits = vec![0.0f32; self.cfg.talker.vocab_size];
        let mut hidden = vec![0.0f32; self.cfg.talker.hidden_size];
        read_f32(&self.gpu, &self.t_logits, &mut logits)?;
        read_f32(&self.gpu, &self.t_hidden, &mut hidden)?;
        Ok((logits, hidden))
    }

    /// Run batched Talker prefill (`16`, `8`, `4`, `1` token chunks), reading logits & hidden once.
    pub fn talker_prefill(&self, prefill: &[f32], prefill_len: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            prefill_len > 0 && prefill_len <= MAX_TALKER_POS,
            "invalid prefill_len {prefill_len}"
        );
        self.t_prefix_cache.borrow_mut().take();
        let h = self.cfg.talker.hidden_size;
        let mut pos = 0usize;
        while pos < prefill_len {
            let rem = prefill_len - pos;
            let chunk = rem.min(PREFILL_CHUNK);
            let rec = if chunk == 1 { &self.t_decode_rec } else { &self.t_prefill_rec };
            write_f32(&self.gpu, &self.t_x, &prefill[pos * h..(pos + chunk) * h])?;
            write_state(
                &self.gpu,
                &self.t_state,
                &FrameState {
                    pos: pos as u32,
                    seq_len: chunk as u32,
                    hist_len: pos as u32,
                    ..Default::default()
                },
            )?;
            self.gpu.submit_recorded(rec)?;
            pos += chunk;
        }
        let mut logits = vec![0.0f32; self.cfg.talker.vocab_size];
        let mut hidden = vec![0.0f32; h];
        read_f32(&self.gpu, &self.t_logits, &mut logits)?;
        read_f32(&self.gpu, &self.t_hidden, &mut hidden)?;
        Ok((logits, hidden))
    }

    /// Run all 15 Code Predictor micro-steps on Vulkan for one frame.
    pub fn predict_frame(
        &self,
        c0: u32,
        last_talker_hidden: &[f32],
        c0_embed: &[f32],
        sample_params: &TtsSampleParams,
        rng: &mut TtsRng,
        mut capture_logits: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<u32>> {
        let th = self.cfg.talker.hidden_size;
        let n_q = self.cfg.talker.num_code_groups;
        let cp_vocab = self.cfg.talker.code_predictor_config.vocab_size;
        let mut cp_params = *sample_params;
        cp_params.repetition_penalty = 1.0;

        let greedy = cp_params.temperature <= 0.0 || !cp_params.temperature.is_finite();
        let can_fast_chain = capture_logits.is_none()
            && self.cp_full_rec.is_some()
            && (greedy || (1..=64).contains(&cp_params.top_k))
            && cp_vocab <= 2048;

        if can_fast_chain {
            let n_res = n_q - 1;
            write_f32_at(&self.gpu, &self.cp_in, 0, last_talker_hidden)?;
            write_f32_at(&self.gpu, &self.cp_in, th, c0_embed)?;
            let scfg = SampleCfg {
                inv_temp: if greedy { 0.0 } else { 1.0 / cp_params.temperature },
                top_k: cp_params.top_k.min(64) as u32,
                top_p: cp_params.top_p,
                vocab: cp_vocab as u32,
                greedy: u32::from(greedy),
                ..Default::default()
            };
            self.gpu.write_buf(&self.cp_sample_cfg, bytes_of(&scfg))?;
            if !greedy {
                let mut us = vec![0.0f32; n_res];
                for u in &mut us {
                    *u = rng.next_f64() as f32;
                }
                write_f32(&self.gpu, &self.cp_rng_u, &us)?;
            }
            self.gpu.submit_recorded(self.cp_full_rec.as_ref().unwrap())?;
            let mut raw = vec![0u32; n_q];
            read_u32(&self.gpu, &self.cp_codes_out, &mut raw)?;
            raw[0] = c0;
            return Ok(raw);
        }

        // Lazy per-step fallback (only compiled if logits capture or top_k == 0 / > 64).
        {
            let mut built = self.cp_fallback_built.lock().unwrap();
            if !*built {
                let cpc = &self.cfg.talker.code_predictor_config;
                let n_res = self.cp_lm_heads.len();
                let mut recs = Vec::with_capacity(n_res);
                for step in 0..n_res {
                    let seq = if step == 0 { 2 } else { 1 };
                    let (r, ps) = record_cp_step(
                        &self.gpu,
                        &self.dummy,
                        &self.cp_layers,
                        &self.cp_norm,
                        &self.cp_lm_heads[step],
                        self.cp_small_to_mtp.as_ref(),
                        &self.cp_state,
                        &self.cp_in,
                        &self._cp_scratch[0],
                        &self._cp_scratch[1],
                        &self._cp_scratch[2],
                        &self._cp_scratch[3],
                        &self._cp_scratch[4],
                        &self._cp_scratch[5],
                        &self._cp_scratch[6],
                        &self._cp_scratch[7],
                        &self._cp_scratch[8],
                        &self._cp_scratch[9],
                        &self.cp_logits,
                        seq,
                        cpc.hidden_size,
                        cpc.num_attention_heads,
                        cpc.num_key_value_heads,
                        cpc.head_dim,
                        cpc.intermediate_size,
                        cpc.rms_norm_eps,
                        cpc.rope_theta,
                    )?;
                    recs.push((r, ps));
                }
                *self.cp_fallback_recs.lock().unwrap() = recs;
                *built = true;
            }
        }
        let fb = self.cp_fallback_recs.lock().unwrap();

        let mut codes = Vec::with_capacity(n_q);
        codes.push(c0);

        // Step 0: [last_talker_hidden, c0_embed] -> KV pos 0, 1
        write_f32_at(&self.gpu, &self.cp_in, 0, last_talker_hidden)?;
        write_f32_at(&self.gpu, &self.cp_in, th, c0_embed)?;
        write_state(
            &self.gpu,
            &self.cp_state,
            &FrameState { pos: 0, seq_len: 2, hist_len: 0, ..Default::default() },
        )?;
        self.gpu.submit_recorded(&fb[0].0)?;
        let mut logits = vec![0.0f32; cp_vocab];
        read_f32(&self.gpu, &self.cp_logits, &mut logits)?;
        let c1 = sample_logits(&logits, &cp_params, rng);
        if let Some(cap) = capture_logits.as_deref_mut() {
            cap.push(logits.clone());
        }
        codes.push(c1);

        // Steps 1..15: single token each at KV pos `step + 1`
        let mut emb_row = vec![0.0f32; th];
        let cp_vocab_sz = self.cfg.talker.code_predictor_config.vocab_size;
        for step in 1..(n_q - 1) {
            let prev = *codes.last().unwrap() as usize;
            read_f32_at(
                &self.gpu,
                &self.cp_emb_packed_gpu,
                ((step - 1) * cp_vocab_sz + prev) * th,
                &mut emb_row,
            )?;
            write_f32_at(&self.gpu, &self.cp_in, 0, &emb_row)?;
            write_state(
                &self.gpu,
                &self.cp_state,
                &FrameState {
                    pos: (step + 1) as u32,
                    seq_len: 1,
                    hist_len: (step + 1) as u32,
                    ..Default::default()
                },
            )?;
            self.gpu.submit_recorded(&fb[step].0)?;
            read_f32(&self.gpu, &self.cp_logits, &mut logits)?;
            let next_c = sample_logits(&logits, &cp_params, rng);
            if let Some(cap) = capture_logits.as_deref_mut() {
                cap.push(logits.clone());
            }
            codes.push(next_c);
        }
        Ok(codes)
    }

    /// Incrementally decode `frames` (`1..=voc_max_chunk`, each 16 code IDs) on Vulkan.
    pub fn vocoder_step(&mut self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        let t0 = frames.len();
        if t0 == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            t0 <= self.voc_max_chunk,
            "vocoder chunk {t0} exceeds max {}",
            self.voc_max_chunk
        );
        let n_q = self.cfg.vocoder.num_quantizers;
        let mut flat = Vec::with_capacity(t0 * n_q);
        for f in frames {
            ensure!(f.len() == n_q, "vocoder frame code count mismatch");
            for &c in f {
                ensure!(
                    (c as usize) < self.cfg.vocoder.codebook_size,
                    "vocoder code {c} out of range"
                );
                flat.push(c);
            }
        }
        write_u32(&self.gpu, &self.voc_codes, &flat)?;
        write_state(
            &self.gpu,
            &self.voc_state,
            &FrameState {
                pos: self.voc_abs_pos as u32,
                seq_len: t0 as u32,
                hist_len: self.voc_hist_len as u32,
                ..Default::default()
            },
        )?;

        if !self.voc_recs.contains_key(&t0) {
            let (rec, pipes) = self.record_vocoder_chunk(t0)?;
            self.voc_pipes_keepalive.extend(pipes);
            self.voc_recs.insert(t0, rec);
        }
        let rec = self.voc_recs.get(&t0).unwrap();
        self.voc_dirty = true;
        self.gpu.submit_recorded(rec)?;

        let n_samples = t0 * self.cfg.vocoder.total_upsample();
        let mut wav = vec![0.0f32; n_samples];
        read_f32(&self.gpu, &self.voc_wav_out, &mut wav)?;

        let max_keep = self.cfg.vocoder.sliding_window.saturating_sub(1);
        self.voc_hist_len = (self.voc_hist_len + t0).min(max_keep);
        self.voc_abs_pos += t0;
        Ok(wav)
    }

    fn record_vocoder_chunk(&self, t0: usize) -> Result<(RecordedCmd, Vec<Pipe>)> {
        let vc = &self.cfg.vocoder;
        ensure!(
            vc.head_dim <= 128,
            "attention requires vocoder head_dim <= 128 (got {})",
            vc.head_dim
        );
        ensure!(
            vc.sliding_window >= 2,
            "vocoder sliding_window must be >= 2 (got {})",
            vc.sliding_window
        );
        let gpu = &self.gpu;
        let dummy = &self.dummy;
        let mut pipes: Vec<Pipe> = Vec::new();
        let mut pushes: Vec<Vec<u8>> = Vec::new();
        macro_rules! add_op {
            ($op:expr, $bufs:expr, $state:expr, $wg:expr, $pc:expr) => {{
                let pipe = compile_op(gpu, dummy, $op, &$bufs, $state, $wg)?;
                let pi = pipes.len();
                pipes.push(pipe);
                let ci = pushes.len();
                pushes.push($pc.bytes());
                (pi, ci)
            }};
        }

        let voc_a = &self._voc_scratch[0];
        let voc_b = &self._voc_scratch[1];
        let voc_c = &self._voc_scratch[2];
        let pt_x = &self._voc_scratch[3];
        let pt_nx = &self._voc_scratch[4];
        let pt_qkv = &self._voc_scratch[5];
        let pt_q = &self._voc_scratch[6];
        let pt_ao = &self._voc_scratch[7];
        let pt_o = &self._voc_scratch[8];
        let pt_gu = &self._voc_scratch[9];
        let pt_swi = &self._voc_scratch[10];
        let pt_down = &self._voc_scratch[11];

        // 1. SplitRVQ gather + dual projection
        let rvq_d = vc.rvq_dim();
        let (p_rvq, p_rvq_i) = add_op!(
            TTS_OP_RVQ_GATHER,
            [&self.voc_codes, &self.voc_sem_cb, &self.voc_ac_cbs, voc_a],
            None,
            64,
            Pc {
                n0: t0 as u32,
                n1: rvq_d as u32,
                n2: vc.codebook_size as u32,
                n3: (vc.num_quantizers - 1) as u32,
                ..Default::default()
            }
        );
        let (p_dproj, p_dproj_i) = add_op!(
            TTS_OP_RVQ_PROJ,
            [voc_a, &self.voc_w_sem, &self.voc_b_sem, &self.voc_w_ac, &self.voc_b_ac, voc_b],
            None,
            128,
            Pc { n0: rvq_d as u32, n1: vc.codebook_dim as u32, n2: t0 as u32, ..Default::default() }
        );

        // 2. pre_conv (voc_b -> voc_a)
        let pre_c_i = push_conv_meta(gpu, dummy, &self.voc_pre_conv, voc_b, voc_a, t0, &mut pipes, &mut pushes)?;

        // 3. pre_transformer input_proj (voc_a -> pt_x)
        let (pin, pin_p, pin_gx, pin_gy) = self.voc_pt_in.record(gpu, dummy, voc_a, pt_x, t0)?;
        let pin_pi = pipes.len();
        pipes.push(pin);
        let pin_i = pushes.len();
        pushes.push(pin_p);

        // 4. 8L SWA=72 pre_transformer
        let pt_h = vc.hidden_size;
        let pt_inter = vc.intermediate_size;
        let pt_kv_dim = vc.kv_dim();
        let mut pt_layer_meta = Vec::with_capacity(self.voc_pt_layers.len());
        for l in &self.voc_pt_layers {
            let (rn1_pi, p_rn1_i) = add_op!(
                TTS_OP_RMSNORM,
                [pt_x, &l.input_norm, pt_nx],
                Some(&self.voc_state),
                128,
                Pc { n0: pt_h as u32, f0: vc.rms_norm_eps, ..Default::default() }
            );
            let (qkvp, qkvp_bytes, qkvgx, qkvgy) = l.qkv_proj.record(gpu, dummy, pt_nx, pt_qkv, t0)?;
            let qkv_pi = pipes.len();
            pipes.push(qkvp);
            let qkvi = pushes.len();
            pushes.push(qkvp_bytes);

            let (rope_pi, rope_pi_i) = add_op!(
                TTS_OP_QK_NORM_ROPE_KV,
                [pt_qkv, pt_q, &l.input_norm, &l.input_norm, &l.k_cache, &l.v_cache],
                Some(&self.voc_state),
                32,
                Pc {
                    n0: vc.num_attention_heads as u32,
                    n1: vc.num_key_value_heads as u32,
                    n2: vc.head_dim as u32,
                    n3: t0 as u32,
                    n4: 0,
                    n5: (vc.sliding_window + self.voc_max_chunk) as u32,
                    f0: vc.rms_norm_eps,
                    f1: vc.rope_theta,
                }
            );
            let (attn_pi, attn_pi_i) = add_op!(
                TTS_OP_ATTN,
                [pt_q, &l.k_cache, &l.v_cache, pt_ao],
                Some(&self.voc_state),
                32,
                Pc {
                    n0: vc.num_attention_heads as u32,
                    n1: vc.num_key_value_heads as u32,
                    n2: vc.head_dim as u32,
                    n3: t0 as u32,
                    n4: vc.sliding_window as u32,
                    f0: 1.0 / (vc.head_dim as f32).sqrt(),
                    ..Default::default()
                }
            );
            let (op_p, op_bytes, ogx, ogy) = l.o_proj.record(gpu, dummy, pt_ao, pt_o, t0)?;
            let o_pi = pipes.len();
            pipes.push(op_p);
            let oi = pushes.len();
            pushes.push(op_bytes);
            let (res1_pi, res1_i) = add_op!(
                TTS_OP_RES_ADD,
                [pt_x, pt_o, l.attn_scale.as_ref().unwrap()],
                None,
                256,
                Pc { n0: (t0 * pt_h) as u32, n1: pt_h as u32, n2: 1, ..Default::default() }
            );
            let (shk_pi, sh_i) = add_op!(
                TTS_OP_SWA_SNAPSHOT,
                [&l.k_cache, &self.voc_pt_k_tmp],
                Some(&self.voc_state),
                256,
                Pc {
                    n0: pt_kv_dim as u32,
                    n1: vc.sliding_window as u32,
                    n2: t0 as u32,
                    ..Default::default()
                }
            );
            let (shv_pi, _) = add_op!(
                TTS_OP_SWA_SNAPSHOT,
                [&l.v_cache, &self.voc_pt_v_tmp],
                Some(&self.voc_state),
                256,
                Pc {
                    n0: pt_kv_dim as u32,
                    n1: vc.sliding_window as u32,
                    n2: t0 as u32,
                    ..Default::default()
                }
            );
            let (rn2_pi, p_rn2_i) = add_op!(
                TTS_OP_RMSNORM,
                [pt_x, &l.post_norm, pt_nx],
                Some(&self.voc_state),
                128,
                Pc { n0: pt_h as u32, f0: vc.rms_norm_eps, ..Default::default() }
            );
            let (gup, gu_bytes, gugx, gugy) = l.gu_proj.record(gpu, dummy, pt_nx, pt_gu, t0)?;
            let gu_pi = pipes.len();
            pipes.push(gup);
            let gui = pushes.len();
            pushes.push(gu_bytes);
            let (swi_pi, swi_i) = add_op!(
                TTS_OP_SWIGLU,
                [pt_gu, pt_swi],
                Some(&self.voc_state),
                256,
                Pc { n0: pt_inter as u32, ..Default::default() }
            );
            let (dp, d_bytes, dgx, dgy) = l.down_proj.record(gpu, dummy, pt_swi, pt_down, t0)?;
            let d_pi = pipes.len();
            pipes.push(dp);
            let di = pushes.len();
            pushes.push(d_bytes);
            let (res2_pi, res2_i) = add_op!(
                TTS_OP_RES_ADD,
                [pt_x, pt_down, l.mlp_scale.as_ref().unwrap()],
                None,
                256,
                Pc { n0: (t0 * pt_h) as u32, n1: pt_h as u32, n2: 1, ..Default::default() }
            );

            pt_layer_meta.push((
                rn1_pi, p_rn1_i, qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_pi_i, attn_pi,
                attn_pi_i, o_pi, oi, ogx, ogy, res1_pi, res1_i, shk_pi, shv_pi, sh_i, rn2_pi,
                p_rn2_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy, res2_pi,
                res2_i,
            ));
        }

        let (fn_pi, p_fn_i) = add_op!(
            TTS_OP_RMSNORM,
            [pt_x, &self.voc_pt_norm, pt_nx],
            Some(&self.voc_state),
            128,
            Pc { n0: pt_h as u32, f0: vc.rms_norm_eps, ..Default::default() }
        );
        let (pout_p, pout_bytes, pout_gx, pout_gy) =
            self.voc_pt_out.record(gpu, dummy, pt_nx, voc_a, t0)?;
        let pout_pi = pipes.len();
        pipes.push(pout_p);
        let pout_i = pushes.len();
        pushes.push(pout_bytes);

        // 5. 2x Upsample
        let mut cur_t = t0;
        let mut up_meta = Vec::new();
        for (up, cnx) in &self.voc_up {
            let (ut_pi, p_ut_i) = add_op!(
                TTS_OP_CONVT_TILED,
                [voc_a, &up.w, &up.bias, voc_b],
                None,
                256,
                Pc {
                    n0: up.in_c as u32,
                    n1: up.out_c as u32,
                    n2: up.stride as u32,
                    n3: cur_t as u32,
                    ..Default::default()
                }
            );
            let next_t = cur_t * up.stride;
            let dw_meta =
                push_conv_meta(gpu, dummy, &cnx.dw, voc_b, voc_c, next_t, &mut pipes, &mut pushes)?;
            let (ln_pi, ln_i) = add_op!(
                TTS_OP_LAYERNORM,
                [voc_c, &cnx.ln_w, &cnx.ln_b, voc_a],
                None,
                128,
                Pc { n0: cnx.dim as u32, n1: next_t as u32, f0: 1e-6, ..Default::default() }
            );
            let (pw1_p, pw1_bytes, pw1_gx, pw1_gy) = cnx.pw1.record(gpu, dummy, voc_a, voc_c, next_t)?;
            let pw1_pi = pipes.len();
            pipes.push(pw1_p);
            let pw1_i = pushes.len();
            pushes.push(pw1_bytes);
            let (gelu_pi, gelu_i) = add_op!(
                TTS_OP_GELU,
                [voc_c],
                None,
                256,
                Pc { n0: (next_t * cnx.dim * 4) as u32, ..Default::default() }
            );
            let (pw2_p, pw2_bytes, pw2_gx, pw2_gy) = cnx.pw2.record(gpu, dummy, voc_c, voc_a, next_t)?;
            let pw2_pi = pipes.len();
            pipes.push(pw2_p);
            let pw2_i = pushes.len();
            pushes.push(pw2_bytes);
            let (gr_pi, gr_i) = add_op!(
                TTS_OP_RES_ADD,
                [voc_b, voc_a, &cnx.gamma],
                None,
                256,
                Pc { n0: (next_t * cnx.dim) as u32, n1: cnx.dim as u32, n2: 1, ..Default::default() }
            );
            up_meta.push((
                ut_pi, p_ut_i, up.out_c, cur_t, next_t, dw_meta, ln_pi, ln_i, pw1_pi, pw1_i,
                pw1_gx, pw1_gy, gelu_pi, gelu_i, pw2_pi, pw2_i, pw2_gx, pw2_gy, gr_pi, gr_i,
                cnx.dim,
            ));
            cur_t = next_t;
        }

        // 6. init_conv (voc_a -> voc_b)
        let init_c_meta =
            push_conv_meta(gpu, dummy, &self.voc_init_conv, voc_a, voc_b, cur_t, &mut pipes, &mut pushes)?;

        // 7. 4x DecoderBlock
        let mut blk_meta = Vec::with_capacity(4);
        for blk in &self.voc_blocks {
            let (sn_pi, sn_i) = add_op!(
                TTS_OP_SNAKE,
                [voc_b, &blk.snake.exp_alpha, &blk.snake.inv_beta, voc_a],
                None,
                256,
                Pc { n0: blk.in_dim as u32, n1: cur_t as u32, ..Default::default() }
            );
            let (up_oa_pi, up_oa_i) = add_op!(
                TTS_OP_CONVT_OA_TILED,
                [
                    voc_a,
                    &blk.up.w,
                    &blk.up.bias,
                    blk.up.carry_in.as_ref().unwrap(),
                    voc_b,
                    blk.up.carry_out.as_ref().unwrap()
                ],
                None,
                256,
                Pc {
                    n0: blk.up.in_c as u32,
                    n1: blk.up.out_c as u32,
                    n2: blk.up.stride as u32,
                    n3: cur_t as u32,
                    ..Default::default()
                }
            );
            let next_t = cur_t * blk.up.stride;
            let mut u_metas = Vec::with_capacity(3);
            for u in &blk.units {
                let (a1_pi, a1_i) = add_op!(
                    TTS_OP_SNAKE,
                    [voc_b, &u.act1.exp_alpha, &u.act1.inv_beta, voc_a],
                    None,
                    256,
                    Pc { n0: u.dim as u32, n1: next_t as u32, ..Default::default() }
                );
                let c1_m = push_conv_meta(gpu, dummy, &u.conv1, voc_a, voc_c, next_t, &mut pipes, &mut pushes)?;
                let (a2_pi, a2_i) = add_op!(
                    TTS_OP_SNAKE,
                    [voc_c, &u.act2.exp_alpha, &u.act2.inv_beta, voc_a],
                    None,
                    256,
                    Pc { n0: u.dim as u32, n1: next_t as u32, ..Default::default() }
                );
                let c2_m = push_conv_meta(gpu, dummy, &u.conv2, voc_a, voc_c, next_t, &mut pipes, &mut pushes)?;
                let (add_pi, add_i) = add_op!(
                    TTS_OP_RES_ADD,
                    [voc_b, voc_c],
                    None,
                    256,
                    Pc { n0: (next_t * u.dim) as u32, n1: u.dim as u32, n2: 0, ..Default::default() }
                );
                u_metas.push((a1_pi, a1_i, c1_m, a2_pi, a2_i, c2_m, add_pi, add_i, u.dim));
            }
            blk_meta.push((sn_pi, sn_i, blk.in_dim, cur_t, up_oa_pi, up_oa_i, blk.out_dim, blk.up.stride, next_t, u_metas));
            cur_t = next_t;
        }

        // 8. out_snake -> out_conv -> clamp
        let (os_pi, os_i) = add_op!(
            TTS_OP_SNAKE,
            [voc_b, &self.voc_out_snake.exp_alpha, &self.voc_out_snake.inv_beta, voc_a],
            None,
            256,
            Pc { n0: self.voc_out_snake.c as u32, n1: cur_t as u32, ..Default::default() }
        );
        let oc_m =
            push_conv_meta(gpu, dummy, &self.voc_out_conv, voc_a, &self.voc_wav_out, cur_t, &mut pipes, &mut pushes)?;
        let (cl_pi, cl_i) = add_op!(
            TTS_OP_CLAMP,
            [&self.voc_wav_out],
            None,
            256,
            Pc { n0: cur_t as u32, ..Default::default() }
        );

        // Build ordered items
        let mut items: Vec<Item<'_>> = Vec::with_capacity(256);
        items.push(Item::Dispatch3(&pipes[p_rvq], &pushes[p_rvq_i], (rvq_d as u32).div_ceil(64), t0 as u32, 1, true));
        items.push(Item::Dispatch3(&pipes[p_dproj], &pushes[p_dproj_i], (vc.codebook_dim as u32).div_ceil(4), t0 as u32, 1, true));
        emit_conv_items(&mut items, &self.voc_pre_conv, &pipes, &pushes, &pre_c_i);
        items.push(Item::Dispatch2(&pipes[pin_pi], &pushes[pin_i], pin_gx, pin_gy, true));

        for (li, m) in pt_layer_meta.into_iter().enumerate() {
            let (rn1_pi, p_rn1_i, qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_pi_i, attn_pi,
                attn_pi_i, o_pi, oi, ogx, ogy, res1_pi, res1_i, shk_pi, shv_pi, sh_i, rn2_pi,
                p_rn2_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy, res2_pi,
                res2_i) = m;
            items.push(Item::Dispatch(&pipes[rn1_pi], &pushes[p_rn1_i], t0 as u32));
            items.push(Item::Dispatch2(&pipes[qkv_pi], &pushes[qkvi], qkvgx, qkvgy, true));
            items.push(Item::Dispatch2(&pipes[rope_pi], &pushes[rope_pi_i], (vc.num_attention_heads + vc.num_key_value_heads) as u32, t0 as u32, true));
            items.push(Item::Dispatch2(&pipes[attn_pi], &pushes[attn_pi_i], vc.num_attention_heads as u32, t0 as u32, true));
            items.push(Item::Dispatch2(&pipes[o_pi], &pushes[oi], ogx, ogy, true));
            items.push(Item::Dispatch(&pipes[res1_pi], &pushes[res1_i], (t0 * pt_h).div_ceil(256) as u32));
            let shift_elems = (vc.sliding_window * pt_kv_dim) as u32;
            items.push(Item::Dispatch(&pipes[shk_pi], &pushes[sh_i], shift_elems.div_ceil(256)));
            items.push(Item::Dispatch(&pipes[shv_pi], &pushes[sh_i], shift_elems.div_ceil(256)));
            let shift_bytes = (vc.sliding_window * pt_kv_dim * 2) as u64;
            items.push(Item::Copy(&self.voc_pt_k_tmp, 0, &self.voc_pt_layers[li].k_cache, 0, shift_bytes));
            items.push(Item::Copy(&self.voc_pt_v_tmp, 0, &self.voc_pt_layers[li].v_cache, 0, shift_bytes));
            items.push(Item::Dispatch(&pipes[rn2_pi], &pushes[p_rn2_i], t0 as u32));
            items.push(Item::Dispatch2(&pipes[gu_pi], &pushes[gui], gugx, gugy, true));
            items.push(Item::Dispatch(&pipes[swi_pi], &pushes[swi_i], (t0 * pt_inter).div_ceil(256) as u32));
            items.push(Item::Dispatch2(&pipes[d_pi], &pushes[di], dgx, dgy, true));
            items.push(Item::Dispatch(&pipes[res2_pi], &pushes[res2_i], (t0 * pt_h).div_ceil(256) as u32));
        }

        items.push(Item::Dispatch(&pipes[fn_pi], &pushes[p_fn_i], t0 as u32));
        items.push(Item::Dispatch2(&pipes[pout_pi], &pushes[pout_i], pout_gx, pout_gy, true));

        for (ui, m) in up_meta.into_iter().enumerate() {
            let (ut_pi, p_ut_i, out_c, prev_t, next_t, dw_meta, ln_pi, ln_i, pw1_pi, pw1_i,
                pw1_gx, pw1_gy, gelu_pi, gelu_i, pw2_pi, pw2_i, pw2_gx, pw2_gy, gr_pi, gr_i,
                dim) = m;
            let stride = self.voc_up[ui].0.stride;
            items.push(Item::Dispatch3(&pipes[ut_pi], &pushes[p_ut_i], out_c.div_ceil(32) as u32, prev_t.div_ceil(32) as u32, stride as u32, true));
            emit_conv_items(&mut items, &self.voc_up[ui].1.dw, &pipes, &pushes, &dw_meta);
            items.push(Item::Dispatch(&pipes[ln_pi], &pushes[ln_i], next_t as u32));
            items.push(Item::Dispatch2(&pipes[pw1_pi], &pushes[pw1_i], pw1_gx, pw1_gy, true));
            items.push(Item::Dispatch(&pipes[gelu_pi], &pushes[gelu_i], (next_t * dim * 4).div_ceil(256) as u32));
            items.push(Item::Dispatch2(&pipes[pw2_pi], &pushes[pw2_i], pw2_gx, pw2_gy, true));
            items.push(Item::Dispatch(&pipes[gr_pi], &pushes[gr_i], (next_t * dim).div_ceil(256) as u32));
            items.push(Item::Copy(voc_b, 0, voc_a, 0, (next_t * dim * 4) as u64));
        }

        emit_conv_items(&mut items, &self.voc_init_conv, &pipes, &pushes, &init_c_meta);

        for (bi, m) in blk_meta.into_iter().enumerate() {
            let (sn_pi, sn_i, in_dim, prev_t, up_oa_pi, up_oa_i, out_dim, stride, next_t, u_metas) = m;
            items.push(Item::Dispatch(&pipes[sn_pi], &pushes[sn_i], (prev_t * in_dim).div_ceil(256) as u32));
            items.push(Item::Dispatch3(&pipes[up_oa_pi], &pushes[up_oa_i], out_dim.div_ceil(32) as u32, (prev_t + 1).div_ceil(32) as u32, stride as u32, true));
            let blk = &self.voc_blocks[bi];
            let carry_bytes = (stride * out_dim * 4) as u64;
            items.push(Item::Copy(blk.up.carry_out.as_ref().unwrap(), 0, blk.up.carry_in.as_ref().unwrap(), 0, carry_bytes));
            for (ui, um) in u_metas.into_iter().enumerate() {
                let (a1_pi, a1_i, c1_m, a2_pi, a2_i, c2_m, add_pi, add_i, dim) = um;
                items.push(Item::Dispatch(&pipes[a1_pi], &pushes[a1_i], (next_t * dim).div_ceil(256) as u32));
                emit_conv_items(&mut items, &blk.units[ui].conv1, &pipes, &pushes, &c1_m);
                items.push(Item::Dispatch(&pipes[a2_pi], &pushes[a2_i], (next_t * dim).div_ceil(256) as u32));
                emit_conv_items(&mut items, &blk.units[ui].conv2, &pipes, &pushes, &c2_m);
                items.push(Item::Dispatch(&pipes[add_pi], &pushes[add_i], (next_t * dim).div_ceil(256) as u32));
            }
        }

        items.push(Item::Dispatch(&pipes[os_pi], &pushes[os_i], (cur_t * self.voc_out_snake.c).div_ceil(256) as u32));
        emit_conv_items(&mut items, &self.voc_out_conv, &pipes, &pushes, &oc_m);
        items.push(Item::Dispatch(&pipes[cl_pi], &pushes[cl_i], cur_t.div_ceil(256) as u32));

        let rec = gpu.record_items(&items)?;
        Ok((rec, pipes))
    }

    fn project_text_tokens_gpu(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.talker.hidden_size;
        let th = self.cfg.talker.text_hidden_size;
        let vocab = self.cfg.talker.text_vocab_size;
        let mut out = vec![0.0f32; ids.len() * h];
        let mut in_buf = vec![0.0f32; PREFILL_CHUNK * th];
        let mut pos = 0usize;
        while pos < ids.len() {
            let rem = ids.len() - pos;
            let (chunk, rec) = if rem >= PREFILL_CHUNK {
                (PREFILL_CHUNK, &self.tp_rec16)
            } else if rem >= 4 {
                (4, &self.tp_rec4)
            } else {
                (1, &self.tp_rec1)
            };
            for r in 0..chunk {
                let id = ids[pos + r] as usize;
                ensure!(id < vocab, "token id {id} out of text vocab");
                let src = &self.text_embedding[id * th..(id + 1) * th];
                let dst = &mut in_buf[r * th..(r + 1) * th];
                for (d, &bits) in dst.iter_mut().zip(src) {
                    *d = f16::from_bits(bits).to_f32();
                }
            }
            write_f32(&self.gpu, &self.tp_in, &in_buf[..chunk * th])?;
            self.gpu.submit_recorded(rec)?;
            read_f32(&self.gpu, &self.tp_out, &mut out[pos * h..(pos + chunk) * h])?;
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
        let text_proj = self.project_text_tokens_gpu(&chat_ids[..body_end])?;
        let tts_bos = &self.tts_bos_proj;
        let tts_eos = &self.tts_eos_proj;
        let tts_pad = &self.tts_pad_proj;

        let spk_owned: Option<Vec<f32>>;
        let speaker_vec: Option<&[f32]> = if let Some(xv) = xvec_speaker {
            ensure!(xv.len() == h, "speaker embedding len {} != talker hidden {h}", xv.len());
            Some(xv)
        } else if let Some(name) = preset_speaker {
            let sid = tc
                .speaker_id(name)
                .ok_or_else(|| anyhow::anyhow!("unknown preset speaker '{name}'"))?;
            spk_owned = Some(
                self.talker_codec_embedding
                    [(sid as usize) * h..(sid as usize + 1) * h]
                    .to_vec(),
            );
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
        let codec_pad_emb = &self.talker_codec_embedding
            [(tc.codec_pad_id as usize) * h..(tc.codec_pad_id as usize + 1) * h];
        let codec_bos_emb = &self.talker_codec_embedding
            [(tc.codec_bos_id as usize) * h..(tc.codec_bos_id as usize + 1) * h];
        let mut codec_seq: Vec<f32> = Vec::with_capacity((codec_prefix.len() + 3) * h);
        for cid in &codec_prefix {
            codec_seq.extend_from_slice(
                &self.talker_codec_embedding[(*cid as usize) * h..(*cid as usize + 1) * h],
            );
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
                out.extend_from_slice(&self.project_text_tokens_gpu(ins_ids)?);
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

    pub fn talker_codec_embed_row(&self, code: u32) -> &[f32] {
        let h = self.cfg.talker.hidden_size;
        &self.talker_codec_embedding[(code as usize) * h..(code as usize + 1) * h]
    }

    pub fn add_residual_codec_embeds(&self, codes: &[u32], acc: &mut [f32]) -> Result<()> {
        let th = self.cfg.talker.hidden_size;
        let cp_vocab = self.cfg.talker.code_predictor_config.vocab_size;
        let mut row = vec![0.0f32; th];
        for (i, &c) in codes[1..].iter().enumerate() {
            read_f32_at(
                &self.gpu,
                &self.cp_emb_packed_gpu,
                (i * cp_vocab + c as usize) * th,
                &mut row,
            )?;
            for d in 0..th {
                acc[d] += row[d];
            }
        }
        Ok(())
    }

    pub fn synthesize_stream<F>(
        &mut self,
        req: &Qwen3TtsRequest<'_>,
        mut on_chunk: F,
    ) -> Result<TtsTiming>
    where
        F: FnMut(&[f32]) -> Result<bool>,
    {
        ensure!(req.max_tokens > 0, "max_tokens must be > 0");
        let chunk_frames = req.streaming_chunk_frames.clamp(1, self.voc_max_chunk);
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
            "prompt ({expected_len}) + max_tokens ({}) exceeds Vulkan TTS KV limit ({MAX_TALKER_POS})",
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
            "prompt ({prefill_len}) + max_tokens ({}) exceeds Vulkan TTS KV limit ({MAX_TALKER_POS})",
            req.max_tokens
        );

        let h = self.cfg.talker.hidden_size;
        let tc = &self.cfg.talker;
        let eos_id = tc.codec_eos_token_id;
        let n_q = tc.num_code_groups;
        let n_res = n_q - 1;
        let cp_vocab = tc.code_predictor_config.vocab_size;
        let mut rng = TtsRng::new(req.seed);
        let mut history_c0 = Vec::with_capacity(req.max_tokens);
        let mut pending: Vec<Vec<u32>> = Vec::with_capacity(chunk_frames);

        let can_cache_prefix = req.instruct_ids.is_none_or(|s| s.is_empty()) && req.chat_ids.len() >= 3;
        let prefix_info: Option<(TalkerPrefixKey, usize)> = if can_cache_prefix {
            let lang_id = tc.resolve_language_id(req.language, req.preset_speaker);
            let speaker = if let Some(xv) = req.xvec_speaker {
                Some(xv.to_vec())
            } else if let Some(name) = req.preset_speaker {
                tc.speaker_id(name)
                    .map(|sid| self.talker_codec_embedding[(sid as usize) * h..(sid as usize + 1) * h].to_vec())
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
        let start_pos = match (&prefix_info, self.t_prefix_cache.borrow().as_ref()) {
            (Some((key, p_len)), Some((cached_key, cached_len)))
                if *cached_len == *p_len && *p_len < prefill_len && cached_key.matches(key) =>
            {
                prefix_cache_hit_tokens = *p_len;
                *p_len
            }
            _ => 0,
        };
        if start_pos == 0 {
            self.t_prefix_cache.borrow_mut().take();
        }

        let cp_greedy = req.sampling.temperature <= 0.0 || !req.sampling.temperature.is_finite();
        let can_fast_chain = self.cp_chain_to_talker_rec.is_some()
            && (cp_greedy || (1..=64).contains(&req.sampling.top_k))
            && cp_vocab <= 2048;
        if can_fast_chain {
            let scfg = SampleCfg {
                inv_temp: if cp_greedy { 0.0 } else { 1.0 / req.sampling.temperature },
                top_k: req.sampling.top_k.min(64) as u32,
                top_p: req.sampling.top_p,
                vocab: cp_vocab as u32,
                greedy: u32::from(cp_greedy),
                ..Default::default()
            };
            self.gpu.write_buf(&self.cp_sample_cfg, bytes_of(&scfg))?;
        }

        let mut pos = start_pos;
        let tp0 = Instant::now();
        while pos < prefill_len {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                self.reset_vocoder_state();
                return Ok(TtsTiming {
                    ttfa_ms: 0.0,
                    prep_ms,
                    prefill_ms: tp0.elapsed().as_secs_f64() * 1e3,
                    talker_ms: tp0.elapsed().as_secs_f64() * 1e3,
                    predictor_ms: 0.0,
                    vocoder_ms: 0.0,
                    total_ms: t_start.elapsed().as_secs_f64() * 1e3,
                    prefix_cache_hit_tokens,
                    frames: 0,
                    sample_rate: self.cfg.sample_rate,
                    stop_reason: reason,
                    eos_hit: false,
                });
            }
            let rem = prefill_len - pos;
            let chunk = rem.min(PREFILL_CHUNK);
            let rec = if chunk == 1 { &self.t_decode_rec } else { &self.t_prefill_rec };
            write_f32(&self.gpu, &self.t_x, &prefill[pos * h..(pos + chunk) * h])?;
            write_state(
                &self.gpu,
                &self.t_state,
                &FrameState {
                    pos: pos as u32,
                    seq_len: chunk as u32,
                    hist_len: pos as u32,
                    ..Default::default()
                },
            )?;
            self.gpu.submit_recorded(rec)?;
            pos += chunk;
        }
        if start_pos == 0 {
            if let Some((key, p_len)) = prefix_info {
                if p_len < prefill_len {
                    *self.t_prefix_cache.borrow_mut() = Some((key, p_len));
                }
            }
        }
        // Talker C0 sampled on the GPU (OP 31 tail on the decode record): greedy or 1..=64 top-k
        // only. Anything else keeps the host path, which reads the logits back every step.
        let t_greedy = cp_greedy;
        let t_on_gpu = can_fast_chain && (t_greedy || (1..=64).contains(&req.sampling.top_k));
        if t_on_gpu {
            let scfg = SampleCfg {
                inv_temp: if t_greedy { 0.0 } else { 1.0 / req.sampling.temperature },
                top_k: req.sampling.top_k.min(64) as u32,
                top_p: req.sampling.top_p,
                vocab: tc.vocab_size as u32,
                greedy: u32::from(t_greedy),
                ..Default::default()
            };
            self.gpu.write_buf(&self.t_sample_cfg, bytes_of(&scfg))?;
            // Prime the Talker decode state once; OP 32 at the end of each decode advances `pos`.
            // The first merged frame's Talker step is the decode the old per-step loop ran at the
            // top of its next iteration: at `pos`, the first slot after the prefill.
            write_state(
                &self.gpu,
                &self.t_state,
                &FrameState { pos: pos as u32, seq_len: 1, hist_len: pos as u32, ..Default::default() },
            )?;
        }
        let mut last_logits = if t_on_gpu { Vec::new() } else { vec![0.0f32; tc.vocab_size] };
        let mut last_hidden = if can_fast_chain { Vec::new() } else { vec![0.0f32; h] };
        let mut rng_us = vec![0.0f32; n_res];
        let mut raw_codes = vec![0u32; n_q];
        // C0 for the next frame when the previous frame's Talker step sampled it on the GPU.
        let mut sampled_next_c0: Option<u32> = None;
        // First C0 after prefill: the prefill record has no sampler tail, so sample it on the host
        // from the prefill logits either way (one 12 KB read per request, not per token).
        let mut prefill_logits = vec![0.0f32; tc.vocab_size];
        read_f32(&self.gpu, &self.t_logits, &mut prefill_logits)?;
        if !t_on_gpu {
            last_logits = prefill_logits.clone();
        }
        if !can_fast_chain {
            read_f32(&self.gpu, &self.t_hidden, &mut last_hidden)?;
        }
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;
        talker_ms += prefill_ms;

        for step in 0..req.max_tokens {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }
            let c0 = if let Some(next) = sampled_next_c0 {
                // The previous frame's Talker step already sampled this frame's C0 on the GPU.
                next
            } else if t_on_gpu {
                // step 0: host-sample the prefill logits (see above).
                apply_talker_masks(&mut prefill_logits, eos_id, &history_c0, req.sampling.repetition_penalty, req.sampling.repetition_window);
                sample_logits(&prefill_logits, &req.sampling, &mut rng)
            } else {
                apply_talker_masks(
                    &mut last_logits,
                    eos_id,
                    &history_c0,
                    req.sampling.repetition_penalty,
                    req.sampling.repetition_window,
                );
                sample_logits(&last_logits, &req.sampling, &mut rng)
            };
            if c0 == eos_id {
                stop_reason = StopReason::Eos;
                break;
            }
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }

            let tp = Instant::now();
            let codes = if can_fast_chain {
                self.gpu.write_buf_at(&self.cp_codes_out, 0, bytes_of(&c0))?;
                if !cp_greedy {
                    for u in &mut rng_us {
                        *u = rng.next_f64() as f32;
                    }
                    write_f32(&self.gpu, &self.cp_rng_u, &rng_us)?;
                }
                // One submission per frame: the Code Predictor chain (which writes the Talker's
                // next input) followed immediately by the Talker decode that samples the next C0
                // and advances its own position. One wait, one 64-byte read of the frame codes.
                let cp_rec: &RecordedCmd = self.cp_chain_to_talker_rec.as_ref().unwrap();
                if t_on_gpu && step + 1 < req.max_tokens {
                    // One submission per frame: the Code Predictor chain (which writes the Talker's
                    // next input) followed immediately by the Talker decode that samples the next
                    // C0 and advances its own position. One wait, one 64-byte read of the codes.
                    if !t_greedy {
                        write_f32(&self.gpu, &self.t_rng_u, &[rng.next_f64() as f32])?;
                    }
                    // The Talker step samples the *next* C0, so the repetition list must already
                    // contain this frame's `c0` (the host path pushes it before sampling).
                    history_c0.push(c0);
                    self.write_talker_rep_list(&history_c0, &req.sampling)?;
                    history_c0.pop();
                    self.gpu.submit_recorded_pair(cp_rec, &self.t_decode_rec)?;
                    let mut one = [0u32; 1];
                    read_u32_at(&self.gpu, &self.cp_codes_out, 0, &mut one)?;
                    read_u32(&self.gpu, &self.cp_codes_out, &mut raw_codes)?;
                    // Slot 0 holds the *next* frame's C0; this frame's codes keep their own.
                    sampled_next_c0 = Some(one[0]);
                    raw_codes[0] = c0;
                } else {
                    self.gpu.submit_recorded(cp_rec)?;
                    read_u32(&self.gpu, &self.cp_codes_out, &mut raw_codes)?;
                    raw_codes[0] = c0;
                }
                raw_codes.clone()
            } else {
                let c0_emb = self.talker_codec_embed_row(c0).to_vec();
                let c = self.predict_frame(c0, &last_hidden, &c0_emb, &req.sampling, &mut rng, None)?;
                raw_codes.copy_from_slice(&c);
                c
            };
            predictor_ms += tp.elapsed().as_secs_f64() * 1e3;

            history_c0.push(c0);
            pending.push(codes);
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
                if can_fast_chain {
                    let tt = Instant::now();
                    // On the merged path the record's OP 32 owns `pos` (it advances once per frame);
                    // the host writes the state only on the per-step host-sampled path.
                    if !t_on_gpu {
                        write_state(
                            &self.gpu,
                            &self.t_state,
                            &FrameState {
                                pos: pos as u32,
                                seq_len: 1,
                                hist_len: pos as u32,
                                ..Default::default()
                            },
                        )?;
                    }
                    if !t_on_gpu {
                        self.gpu.submit_recorded(&self.t_decode_rec)?;
                        read_f32(&self.gpu, &self.t_logits, &mut last_logits)?;
                    }
                    talker_ms += tt.elapsed().as_secs_f64() * 1e3;
                } else {
                    let c0_emb = self.talker_codec_embed_row(c0);
                    let mut next_emb = tts_pad.clone();
                    for d in 0..h {
                        next_emb[d] += c0_emb[d];
                    }
                    self.add_residual_codec_embeds(&raw_codes, &mut next_emb)?;
                    let tt = Instant::now();
                    let (lg, hd) = self.talker_step_inner(&next_emb, pos)?;
                    talker_ms += tt.elapsed().as_secs_f64() * 1e3;
                    last_logits = lg;
                    last_hidden = hd;
                }
                pos += 1;
            }
        }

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

type ConvMeta = (usize, usize, u32, u32, usize, usize, usize); // (conv_pi, conv_p_i, gx, gy, hist_pi, hist_p_i, t_len)

fn push_conv_meta(
    gpu: &Gpu,
    dummy: &Buf,
    c: &GpuCausalConv,
    x: &Buf,
    out: &Buf,
    t_len: usize,
    pipes: &mut Vec<Pipe>,
    pushes: &mut Vec<Vec<u8>>,
) -> Result<ConvMeta> {
    let conv_pi = pipes.len();
    let (conv_p_i, gx, gy) = if c.depthwise {
        let pipe = compile_op(
            gpu,
            dummy,
            TTS_OP_DW_CONV,
            &[&c.hist, x, &c.w, &c.bias, out],
            None,
            64,
        )?;
        pipes.push(pipe);
        let ci = pushes.len();
        pushes.push(
            Pc {
                n0: c.in_c as u32,
                n1: c.k as u32,
                n2: t_len as u32,
                n3: c.pad as u32,
                ..Default::default()
            }
            .bytes(),
        );
        (ci, (c.in_c as u32).div_ceil(64), t_len as u32)
    } else if c.k <= 8 && (c.k - 1) * c.dilation <= 64 && c.in_c % 16 == 0 && c.out_c % 4 == 0 {
        // Tiled causal conv: 128 timesteps x 16 out channels per workgroup (wg 512).
        let pipe = compile_op(
            gpu,
            dummy,
            TTS_OP_CONV_TILED,
            &[&c.hist, x, &c.w, &c.bias, out],
            None,
            512,
        )?;
        pipes.push(pipe);
        let ci = pushes.len();
        pushes.push(
            Pc {
                n0: c.in_c as u32,
                n1: c.out_c as u32,
                n2: c.k as u32,
                n3: c.dilation as u32,
                n4: t_len as u32,
                n5: c.pad as u32,
                ..Default::default()
            }
            .bytes(),
        );
        (ci, c.out_c.div_ceil(32) as u32, t_len.div_ceil(256) as u32)
    } else {
        let pipe = compile_op(
            gpu,
            dummy,
            TTS_OP_CAUSAL_CONV,
            &[&c.hist, x, &c.w, &c.bias, out],
            None,
            128,
        )?;
        pipes.push(pipe);
        let ci = pushes.len();
        pushes.push(
            Pc {
                n0: c.in_c as u32,
                n1: c.out_c as u32,
                n2: c.k as u32,
                n3: c.dilation as u32,
                n4: t_len as u32,
                n5: c.pad as u32,
                ..Default::default()
            }
            .bytes(),
        );
        (ci, c.out_c.div_ceil(4) as u32, t_len.div_ceil(4) as u32)
    };
    let (hist_pi, hist_p_i) = if c.pad > 0 {
        let pipe = compile_op(
            gpu,
            dummy,
            TTS_OP_HIST_TAIL,
            &[&c.hist, x, &c.hist_tmp],
            None,
            256,
        )?;
        let pi = pipes.len();
        pipes.push(pipe);
        let ci = pushes.len();
        pushes.push(
            Pc {
                n0: c.in_c as u32,
                n1: t_len as u32,
                n2: c.pad as u32,
                ..Default::default()
            }
            .bytes(),
        );
        (pi, ci)
    } else {
        (usize::MAX, 0)
    };
    Ok((conv_pi, conv_p_i, gx, gy, hist_pi, hist_p_i, t_len))
}

fn emit_conv_items<'a>(
    items: &mut Vec<Item<'a>>,
    c: &'a GpuCausalConv,
    pipes: &'a [Pipe],
    pushes: &'a [Vec<u8>],
    meta: &ConvMeta,
) {
    let (conv_pi, conv_p_i, gx, gy, hist_pi, hist_p_i, _) = *meta;
    items.push(Item::Dispatch2(&pipes[conv_pi], &pushes[conv_p_i], gx, gy, true));
    if c.pad > 0 {
        let elems = (c.pad * c.in_c) as u32;
        items.push(Item::Dispatch(&pipes[hist_pi], &pushes[hist_p_i], elems.div_ceil(256)));
        items.push(Item::Copy(&c.hist_tmp, 0, &c.hist, 0, (elems * 4) as u64));
    }
}

#[allow(clippy::too_many_arguments)]
fn record_transformer_step(
    gpu: &Gpu,
    dummy: &Buf,
    layers: &[GpuTransformerLayer],
    final_norm: &Buf,
    head: &GpuWeight,
    state: &Buf,
    x: &Buf,
    nx: &Buf,
    qkv: &Buf,
    q: &Buf,
    ao: &Buf,
    o: &Buf,
    gu: &Buf,
    swi: &Buf,
    down: &Buf,
    hidden_chunk: &Buf,
    hidden_out: &Buf,
    logits_out: &Buf,
    max_seq: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
    window: u32,
    apply_qk_norm: bool,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    record_transformer_inner(
        gpu,
        dummy,
        layers,
        final_norm,
        head,
        None,
        state,
        x,
        x,
        nx,
        qkv,
        q,
        ao,
        o,
        gu,
        swi,
        down,
        hidden_chunk,
        hidden_out,
        logits_out,
        max_seq,
        hidden,
        n_q,
        n_kv,
        head_dim,
        inter,
        eps,
        rope_theta,
        window,
        apply_qk_norm,
        None,
    )
}

/// Like [`record_transformer_step`], optionally appending the on-GPU Talker C0 sampler.
#[allow(clippy::too_many_arguments)]
fn record_transformer_step_with_tail(
    gpu: &Gpu,
    dummy: &Buf,
    layers: &[GpuTransformerLayer],
    final_norm: &Buf,
    head: &GpuWeight,
    state: &Buf,
    x: &Buf,
    nx: &Buf,
    qkv: &Buf,
    q: &Buf,
    ao: &Buf,
    o: &Buf,
    gu: &Buf,
    swi: &Buf,
    down: &Buf,
    hidden_chunk: &Buf,
    hidden_out: &Buf,
    logits_out: &Buf,
    max_seq: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
    window: u32,
    apply_qk_norm: bool,
    sampler: Option<TalkerSamplerTail<'_>>,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    record_transformer_inner(
        gpu, dummy, layers, final_norm, head, None, state, x, x, nx, qkv, q, ao, o, gu, swi,
        down, hidden_chunk, hidden_out, logits_out, max_seq, hidden, n_q, n_kv, head_dim, inter,
        eps, rope_theta, window, apply_qk_norm, sampler,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_cp_step(
    gpu: &Gpu,
    dummy: &Buf,
    layers: &[GpuTransformerLayer],
    final_norm: &Buf,
    head: &GpuWeight,
    small_to_mtp: Option<&GpuWeight>,
    state: &Buf,
    cp_in: &Buf,
    cp_x: &Buf,
    nx: &Buf,
    qkv: &Buf,
    q: &Buf,
    ao: &Buf,
    o: &Buf,
    gu: &Buf,
    swi: &Buf,
    down: &Buf,
    hidden_out: &Buf,
    logits_out: &Buf,
    seq_len: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    let x_buf = if small_to_mtp.is_some() { cp_x } else { cp_in };
    record_transformer_inner(
        gpu,
        dummy,
        layers,
        final_norm,
        head,
        small_to_mtp,
        state,
        cp_in,
        x_buf,
        nx,
        qkv,
        q,
        ao,
        o,
        gu,
        swi,
        down,
        hidden_out,
        o,
        logits_out,
        seq_len,
        hidden,
        n_q,
        n_kv,
        head_dim,
        inter,
        eps,
        rope_theta,
        0,
        true,
        None,
    )
}

/// Build a transformer recording whose active row count is read from `state.seq_len` at run time.
/// `max_seq` only sizes the dispatch grids (must be >= any runtime `seq_len`).
#[allow(clippy::too_many_arguments)]
fn record_transformer_inner(
    gpu: &Gpu,
    dummy: &Buf,
    layers: &[GpuTransformerLayer],
    final_norm: &Buf,
    head: &GpuWeight,
    pre_proj: Option<&GpuWeight>,
    state: &Buf,
    in_buf: &Buf,
    x: &Buf,
    nx: &Buf,
    qkv: &Buf,
    q: &Buf,
    ao: &Buf,
    o: &Buf,
    gu: &Buf,
    swi: &Buf,
    down: &Buf,
    hidden_chunk: &Buf,
    hidden_last: &Buf,
    logits_out: &Buf,
    max_seq: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
    window: u32,
    apply_qk_norm: bool,
    sampler: Option<TalkerSamplerTail<'_>>,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    ensure!(
        head_dim <= 128,
        "attention requires head_dim <= 128 (got {head_dim})"
    );
    let mut pipes: Vec<Pipe> = Vec::new();
    let mut pushes: Vec<Vec<u8>> = Vec::new();
    macro_rules! add_op {
        ($op:expr, $bufs:expr, $state:expr, $wg:expr, $pc:expr) => {{
            let pipe = compile_op(gpu, dummy, $op, &$bufs, $state, $wg)?;
            let pi = pipes.len();
            pipes.push(pipe);
            let ci = pushes.len();
            pushes.push($pc.bytes());
            (pi, ci)
        }};
    }

    let proj_meta = if let Some(pp) = pre_proj {
        let (p, pb, gx, gy) = pp.record_dyn(gpu, dummy, in_buf, x, state, max_seq)?;
        let idx = pipes.len();
        pipes.push(p);
        let pi = pushes.len();
        pushes.push(pb);
        Some((idx, pi, gx, gy))
    } else {
        None
    };

    let (rn0_pi, rn0_i) = add_op!(
        TTS_OP_RMSNORM,
        [x, &layers[0].input_norm, nx],
        Some(state),
        128,
        Pc { n0: hidden as u32, f0: eps, ..Default::default() }
    );

    let fn_dst = if max_seq == 1 { hidden_last } else { hidden_chunk };
    let mut lmeta = Vec::with_capacity(layers.len());
    for (li, l) in layers.iter().enumerate() {
        let (qkvp, qkvb, qkvgx, qkvgy) = l.qkv_proj.record_dyn(gpu, dummy, nx, qkv, state, max_seq)?;
        let qkv_pi = pipes.len();
        pipes.push(qkvp);
        let qkvi = pushes.len();
        pushes.push(qkvb);

        let qn = l.q_norm.as_ref().unwrap_or(&l.input_norm);
        let kn = l.k_norm.as_ref().unwrap_or(&l.input_norm);
        let fused_attn = max_seq == 1 && (head_dim == 64 || head_dim == 128);
        let (rope_pi, rope_i) = if fused_attn {
            add_op!(
                TTS_OP_ROPE_ATTN_FUSED,
                [qkv, &l.k_cache, &l.v_cache, ao, qn, kn],
                Some(state),
                32 * (n_q + n_kv) as u32,
                Pc {
                    n0: n_q as u32,
                    n1: n_kv as u32,
                    n2: head_dim as u32,
                    n3: u32::from(apply_qk_norm),
                    n4: window,
                    n5: MAX_TALKER_POS as u32,
                    f0: eps,
                    f1: rope_theta,
                    ..Default::default()
                }
            )
        } else {
            add_op!(
                TTS_OP_QK_NORM_ROPE_KV,
                [qkv, q, qn, kn, &l.k_cache, &l.v_cache],
                Some(state),
                32,
                Pc {
                    n0: n_q as u32,
                    n1: n_kv as u32,
                    n2: head_dim as u32,
                    n4: u32::from(apply_qk_norm),
                    n5: MAX_TALKER_POS as u32,
                    f0: eps,
                    f1: rope_theta,
                    ..Default::default()
                }
            )
        };
        let (attn_pi, attn_i) = if fused_attn {
            (usize::MAX, usize::MAX)
        } else {
            add_op!(
                TTS_OP_ATTN,
                [q, &l.k_cache, &l.v_cache, ao],
                Some(state),
                32,
                Pc {
                    n0: n_q as u32,
                    n1: n_kv as u32,
                    n2: head_dim as u32,
                    n4: window,
                    f0: 1.0 / (head_dim as f32).sqrt(),
                    ..Default::default()
                }
            )
        };
        let (op_p, ob, ogx, ogy) = l.o_proj.record_dyn(gpu, dummy, ao, o, state, max_seq)?;
        let o_pi = pipes.len();
        pipes.push(op_p);
        let oi = pushes.len();
        pushes.push(ob);
        let (rn_post_pi, rn_post_i) = add_op!(
            TTS_OP_RES_ADD_RMSNORM,
            [x, o, &l.post_norm, nx],
            Some(state),
            128,
            Pc { n0: hidden as u32, f0: eps, ..Default::default() }
        );
        let (gup, gub, gugx, gugy) = l.gu_proj.record_dyn(gpu, dummy, nx, gu, state, max_seq)?;
        let gu_pi = pipes.len();
        pipes.push(gup);
        let gui = pushes.len();
        pushes.push(gub);
        let (swi_pi, swi_i) = add_op!(
            TTS_OP_SWIGLU,
            [gu, swi],
            Some(state),
            256,
            Pc { n0: inter as u32, ..Default::default() }
        );
        let (dp, db, dgx, dgy) = l.down_proj.record_dyn(gpu, dummy, swi, down, state, max_seq)?;
        let d_pi = pipes.len();
        pipes.push(dp);
        let di = pushes.len();
        pushes.push(db);

        let (next_norm, next_dst) = if li + 1 < layers.len() {
            (&layers[li + 1].input_norm, nx)
        } else {
            (final_norm, fn_dst)
        };
        let (rn_next_pi, rn_next_i) = add_op!(
            TTS_OP_RES_ADD_RMSNORM,
            [x, down, next_norm, next_dst],
            Some(state),
            128,
            Pc { n0: hidden as u32, f0: eps, ..Default::default() }
        );
        lmeta.push((
            qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_i, attn_pi, attn_i, o_pi, oi, ogx, ogy,
            rn_post_pi, rn_post_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy,
            rn_next_pi, rn_next_i,
        ));
    }

    let (hp, hb, hgx, hgy) = head.record(gpu, dummy, hidden_last, logits_out, 1)?;
    let h_pi = pipes.len();
    pipes.push(hp);
    let hi = pushes.len();
    pushes.push(hb);

    let copy_meta = if max_seq > 1 {
        Some(add_op!(
            TTS_OP_COPY_LAST_ROW,
            [hidden_chunk, hidden_last],
            Some(state),
            256,
            Pc { n0: hidden as u32, ..Default::default() }
        ))
    } else {
        None
    };

    // On-GPU Talker C0 sampler straight after the LM head (single-token decode only). Compiled
    // here, before `items` borrows `pipes` / `pushes`.
    let sampler_meta = match sampler {
        Some(t) => Some(add_op!(
            TTS_OP_TALKER_SAMPLER,
            [logits_out, t.cfg, t.rng_u, t.out, t.rep_list],
            None,
            256,
            Pc { n0: t.eos, n1: 0, n2: t.vocab, f1: 1.0, ..Default::default() }
        )),
        None => None,
    };
    let has_sampler = sampler_meta.is_some();
    let (adv_pi, adv_ci) = if has_sampler {
        add_op!(TTS_OP_FRAME_ADVANCE, [hidden_chunk], Some(state), 32, Pc::default())
    } else {
        (usize::MAX, usize::MAX)
    };

    let mut items: Vec<Item<'_>> = Vec::new();
    if let Some((idx, pi, gx, gy)) = proj_meta {
        items.push(Item::Dispatch2(&pipes[idx], &pushes[pi], gx, gy, true));
    }
    items.push(Item::Dispatch(&pipes[rn0_pi], &pushes[rn0_i], max_seq as u32));
    for m in lmeta {
        let (qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_i, attn_pi, attn_i, o_pi, oi, ogx, ogy,
            rn_post_pi, rn_post_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy,
            rn_next_pi, rn_next_i) = m;
        items.push(Item::Dispatch2(&pipes[qkv_pi], &pushes[qkvi], qkvgx, qkvgy, true));
        if attn_pi == usize::MAX {
            items.push(Item::Dispatch(&pipes[rope_pi], &pushes[rope_i], 1));
        } else {
            items.push(Item::Dispatch2(&pipes[rope_pi], &pushes[rope_i], (n_q + n_kv) as u32, max_seq as u32, true));
            items.push(Item::Dispatch2(&pipes[attn_pi], &pushes[attn_i], n_q as u32, max_seq as u32, true));
        }
        items.push(Item::Dispatch2(&pipes[o_pi], &pushes[oi], ogx, ogy, true));
        items.push(Item::Dispatch(&pipes[rn_post_pi], &pushes[rn_post_i], max_seq as u32));
        items.push(Item::Dispatch2(&pipes[gu_pi], &pushes[gui], gugx, gugy, true));
        items.push(Item::Dispatch(&pipes[swi_pi], &pushes[swi_i], (max_seq * inter).div_ceil(256) as u32));
        items.push(Item::Dispatch2(&pipes[d_pi], &pushes[di], dgx, dgy, true));
        items.push(Item::Dispatch(&pipes[rn_next_pi], &pushes[rn_next_i], max_seq as u32));
    }
    if let Some((pi, ci)) = copy_meta {
        items.push(Item::Dispatch(&pipes[pi], &pushes[ci], (hidden as u32).div_ceil(256)));
    }
    items.push(Item::Dispatch2(&pipes[h_pi], &pushes[hi], hgx, hgy, true));
    if let Some((pi, ci)) = sampler_meta {
        items.push(Item::Dispatch(&pipes[pi], &pushes[ci], 1));
        // Also advances the Talker FrameState, so replaying this record once per frame (behind the
        // Code Predictor chain, in one submission) steps `pos` without the host.
        items.push(Item::Dispatch(&pipes[adv_pi], &pushes[adv_ci], 1));
    }

    // A sampler-tailed decode is submitted directly behind the Code Predictor chain in one
    // `submit_recorded_pair`, so it needs the leading cross-command-buffer barrier to see OP 24's
    // Talker input.
    let rec = if has_sampler { gpu.record_items_continuation(&items)? } else { gpu.record_items(&items)? };
    Ok((rec, pipes))
}

impl Qwen3TtsVulkan {
    /// Upload the Talker repetition-penalty list for OP 31: `[count, unique recent c0 ids...]` with
    /// the penalty factor (f32 bits) in word 64. Mirrors `apply_talker_masks`: unique ids over the
    /// request's repetition window; a penalty of 1.0 leaves every logit unchanged.
    fn write_talker_rep_list(&self, history: &[u32], params: &TtsSampleParams) -> Result<()> {
        let start = history.len().saturating_sub(params.repetition_window);
        let mut seen: Vec<u32> = Vec::new();
        for &t in &history[start..] {
            if !seen.contains(&t) {
                seen.push(t);
            }
        }
        seen.truncate(64);
        let mut list = [0u32; 65];
        list[0] = seen.len() as u32;
        for (i, t) in seen.iter().enumerate() {
            list[1 + i] = *t;
        }
        list[64] = params.repetition_penalty.to_bits();
        self.gpu.write_buf(&self.t_rep_list, bytes_of(&list))
    }
}

/// Buffers for the on-GPU Talker C0 sampler appended to a single-token decode record.
struct TalkerSamplerTail<'a> {
    cfg: &'a Buf,
    rng_u: &'a Buf,
    out: &'a Buf,
    rep_list: &'a Buf,
    eos: u32,
    vocab: u32,
}

#[allow(clippy::too_many_arguments)]
fn record_text_proj(
    gpu: &Gpu,
    dummy: &Buf,
    fc1_w: &Buf,
    fc1_b: &Buf,
    fc2_w: &Buf,
    fc2_b: &Buf,
    tp_in: &Buf,
    tp_mid: &Buf,
    tp_out: &Buf,
    th: usize,
    fc1_out: usize,
    h: usize,
    m_rows: usize,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    let p1 = Pc { n0: th as u32, n1: fc1_out as u32, n2: m_rows as u32, n3: 1, ..Default::default() };
    let p2 = Pc { n0: fc1_out as u32, n1: h as u32, n2: m_rows as u32, n3: 0, ..Default::default() };
    let pipe1 = compile_op(
        gpu,
        dummy,
        TTS_OP_TEXT_GEMM,
        &[tp_in, fc1_w, fc1_b, tp_mid],
        None,
        256,
    )?;
    let pipe2 = compile_op(
        gpu,
        dummy,
        TTS_OP_TEXT_GEMM,
        &[tp_mid, fc2_w, fc2_b, tp_out],
        None,
        256,
    )?;
    let gy = m_rows.div_ceil(4) as u32;
    let b1 = p1.bytes();
    let b2 = p2.bytes();
    let items = [
        Item::Dispatch2(&pipe1, &b1, fc1_out.div_ceil(8) as u32, gy, true),
        Item::Dispatch2(&pipe2, &b2, h.div_ceil(8) as u32, gy, true),
    ];
    let rec = gpu.record_items(&items)?;
    Ok((rec, vec![pipe1, pipe2]))
}

#[allow(clippy::too_many_arguments)]
fn record_cp_full_chain(
    gpu: &Gpu,
    dummy: &Buf,
    layers: &[GpuTransformerLayer],
    final_norm: &Buf,
    heads: &[GpuWeight],
    small_to_mtp: Option<&GpuWeight>,
    emb_packed_gpu: &Buf,
    cp_vocab: usize,
    states: &[Buf],
    cp_in: &Buf,
    cp_x: &Buf,
    nx: &Buf,
    qkv: &Buf,
    q: &Buf,
    ao: &Buf,
    o: &Buf,
    gu: &Buf,
    swi: &Buf,
    down: &Buf,
    hidden_out: &Buf,
    logits_out: &Buf,
    sample_cfg: &Buf,
    rng_u: &Buf,
    codes_out: &Buf,
    talker_chain: Option<(&Buf, &Buf, &Buf, &Buf)>,
    talker_h: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    rope_theta: f32,
) -> Result<(RecordedCmd, Vec<Pipe>)> {
    ensure!(
        head_dim <= 128,
        "attention requires head_dim <= 128 (got {head_dim})"
    );
    let n_res = heads.len();
    let use_cp_x = small_to_mtp.is_some() || talker_chain.is_some();
    let x_buf = if use_cp_x { cp_x } else { cp_in };
    let mut pipes: Vec<Pipe> = Vec::new();
    let mut pushes: Vec<Vec<u8>> = Vec::new();
    macro_rules! add_op {
        ($op:expr, $bufs:expr, $state:expr, $wg:expr, $pc:expr) => {{
            let pipe = compile_op(gpu, dummy, $op, &$bufs, $state, $wg)?;
            let pi = pipes.len();
            pipes.push(pipe);
            let ci = pushes.len();
            pushes.push($pc.bytes());
            (pi, ci)
        }};
    }

    let c0_gather = if let Some((_, t_codec_emb, _, _)) = talker_chain {
        let g = add_op!(
            TTS_OP_EMBED_GATHER,
            [t_codec_emb, codes_out, cp_in],
            None,
            256,
            Pc { n0: talker_h as u32, n1: 1, n2: 0, n3: 0, n4: talker_h as u32, ..Default::default() }
        );
        Some(g)
    } else {
        None
    };

    type CpLayerMeta = (
        usize, usize, u32, u32, // qkv
        usize, usize,           // rope
        usize, usize,           // attn
        usize, usize, u32, u32, // o
        usize, usize,           // res_rmsnorm post
        usize, usize, u32, u32, // gu
        usize, usize,           // swi
        usize, usize, u32, u32, // down
        usize, usize,           // res_rmsnorm next/final
    );
    type StepMeta = (
        Option<(usize, usize)>,
        Option<(usize, usize, u32, u32)>,
        usize,
        usize, usize,
        Vec<CpLayerMeta>,
        usize, usize, u32, u32,
        usize, usize,
    );

    let mut steps_meta: Vec<StepMeta> = Vec::with_capacity(n_res);
    for step in 0..n_res {
        let seq_len = if step == 0 { 2usize } else { 1usize };
        let gather = if step > 0 {
            let row_off = (step - 1) * cp_vocab;
            let dst_buf = if small_to_mtp.is_some() { cp_in } else { x_buf };
            let g = add_op!(
                TTS_OP_EMBED_GATHER,
                [emb_packed_gpu, codes_out, dst_buf],
                None,
                256,
                Pc { n0: talker_h as u32, n1: 1, n2: step as u32, n3: row_off as u32, n4: 0, ..Default::default() }
            );
            Some(g)
        } else {
            None
        };
        let st = &states[step];
        let proj_meta = if let Some(pp) = small_to_mtp {
            let (p, pb, gx, gy) = pp.record_dyn(gpu, dummy, cp_in, x_buf, st, seq_len)?;
            let idx = pipes.len();
            pipes.push(p);
            let pi = pushes.len();
            pushes.push(pb);
            Some((idx, pi, gx, gy))
        } else {
            None
        };
        let (rn0_pi, rn0_i) = add_op!(
            TTS_OP_RMSNORM,
            [x_buf, &layers[0].input_norm, nx],
            Some(st),
            128,
            Pc { n0: hidden as u32, f0: eps, ..Default::default() }
        );
        let fn_dst = if seq_len == 1 { o } else { hidden_out };
        let mut lmeta = Vec::with_capacity(layers.len());
        for (li, l) in layers.iter().enumerate() {
            let (qkvp, qkvb, qkvgx, qkvgy) = l.qkv_proj.record_dyn(gpu, dummy, nx, qkv, st, seq_len)?;
            let qkv_pi = pipes.len();
            pipes.push(qkvp);
            let qkvi = pushes.len();
            pushes.push(qkvb);
            let qn = l.q_norm.as_ref().unwrap_or(&l.input_norm);
            let kn = l.k_norm.as_ref().unwrap_or(&l.input_norm);
            let fused_attn = seq_len == 1 && (head_dim == 64 || head_dim == 128);
            let (rope_pi, rope_i, attn_pi, attn_i) = if fused_attn {
                let (pi, ci) = add_op!(
                    TTS_OP_ROPE_ATTN_FUSED,
                    [qkv, &l.k_cache, &l.v_cache, ao, qn, kn],
                    Some(st),
                    32 * (n_q + n_kv) as u32,
                    Pc {
                        n0: n_q as u32,
                        n1: n_kv as u32,
                        n2: head_dim as u32,
                        n3: 1,
                        n4: 0,
                        n5: MAX_CP_POS as u32,
                        f0: eps,
                        f1: rope_theta,
                        ..Default::default()
                    }
                );
                (pi, ci, usize::MAX, usize::MAX)
            } else {
                let (pi, ci) = add_op!(
                    TTS_OP_QK_NORM_ROPE_KV,
                    [qkv, q, qn, kn, &l.k_cache, &l.v_cache],
                    Some(st),
                    32,
                    Pc {
                        n0: n_q as u32,
                        n1: n_kv as u32,
                        n2: head_dim as u32,
                        n4: 1,
                        n5: MAX_CP_POS as u32,
                        f0: eps,
                        f1: rope_theta,
                        ..Default::default()
                    }
                );
                let (ai, aci) = add_op!(
                    TTS_OP_ATTN,
                    [q, &l.k_cache, &l.v_cache, ao],
                    Some(st),
                    32,
                    Pc {
                        n0: n_q as u32,
                        n1: n_kv as u32,
                        n2: head_dim as u32,
                        n4: 0,
                        f0: 1.0 / (head_dim as f32).sqrt(),
                        ..Default::default()
                    }
                );
                (pi, ci, ai, aci)
            };
            let (op_p, ob, ogx, ogy) = l.o_proj.record_dyn(gpu, dummy, ao, o, st, seq_len)?;
            let o_pi = pipes.len();
            pipes.push(op_p);
            let oi = pushes.len();
            pushes.push(ob);
            let (rn_post_pi, rn_post_i) = add_op!(
                TTS_OP_RES_ADD_RMSNORM,
                [x_buf, o, &l.post_norm, nx],
                Some(st),
                128,
                Pc { n0: hidden as u32, f0: eps, ..Default::default() }
            );
            let (gup, gub, gugx, gugy) = l.gu_proj.record_dyn(gpu, dummy, nx, gu, st, seq_len)?;
            let gu_pi = pipes.len();
            pipes.push(gup);
            let gui = pushes.len();
            pushes.push(gub);
            let (swi_pi, swi_i) = add_op!(
                TTS_OP_SWIGLU,
                [gu, swi],
                Some(st),
                256,
                Pc { n0: inter as u32, ..Default::default() }
            );
            let (dp, db, dgx, dgy) = l.down_proj.record_dyn(gpu, dummy, swi, down, st, seq_len)?;
            let d_pi = pipes.len();
            pipes.push(dp);
            let di = pushes.len();
            pushes.push(db);
            let (next_norm, next_dst) = if li + 1 < layers.len() {
                (&layers[li + 1].input_norm, nx)
            } else {
                (final_norm, fn_dst)
            };
            let (rn_next_pi, rn_next_i) = add_op!(
                TTS_OP_RES_ADD_RMSNORM,
                [x_buf, down, next_norm, next_dst],
                Some(st),
                128,
                Pc { n0: hidden as u32, f0: eps, ..Default::default() }
            );
            lmeta.push((
                qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_i, attn_pi, attn_i, o_pi, oi, ogx, ogy,
                rn_post_pi, rn_post_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy,
                rn_next_pi, rn_next_i,
            ));
        }
        let (hp, hb, hgx, hgy) = heads[step].record(gpu, dummy, o, logits_out, 1)?;
        let h_pi = pipes.len();
        pipes.push(hp);
        let hi = pushes.len();
        pushes.push(hb);
        let (smp_pi, smp_i) = add_op!(
            TTS_OP_SAMPLER,
            [logits_out, sample_cfg, rng_u, codes_out],
            None,
            256,
            Pc { n0: step as u32, n1: (step + 1) as u32, ..Default::default() }
        );
        steps_meta.push((gather, proj_meta, seq_len, rn0_pi, rn0_i, lmeta, h_pi, hi, hgx, hgy, smp_pi, smp_i));
    }

    let accum_next = if let Some((_, _, tts_pad_gpu, t_x)) = talker_chain {
        let a = add_op!(
            TTS_OP_NEXT_EMBED,
            [tts_pad_gpu, cp_in, emb_packed_gpu, codes_out, t_x],
            None,
            256,
            Pc { n0: talker_h as u32, n1: n_res as u32, n2: cp_vocab as u32, n3: talker_h as u32, ..Default::default() }
        );
        Some(a)
    } else {
        None
    };

    let mut items: Vec<Item<'_>> = Vec::with_capacity(steps_meta.len() * 52 + 4);
    if let Some((t_hidden, _, _, _)) = talker_chain {
        items.push(Item::Copy(t_hidden, 0, cp_in, 0, (talker_h * 4) as u64));
    }
    if let Some((gpi, gi)) = c0_gather {
        items.push(Item::Dispatch(&pipes[gpi], &pushes[gi], (talker_h as u32).div_ceil(256)));
    }
    if talker_chain.is_some() && small_to_mtp.is_none() {
        items.push(Item::Copy(cp_in, 0, cp_x, 0, (2 * talker_h * 4) as u64));
    }
    for (gather, proj_meta, seq_len, rn0_pi, rn0_i, lmeta, h_pi, hi, hgx, hgy, smp_pi, smp_i) in steps_meta {
        if let Some((gpi, gi)) = gather {
            items.push(Item::Dispatch(&pipes[gpi], &pushes[gi], (talker_h as u32).div_ceil(256)));
        }
        if let Some((idx, pi, gx, gy)) = proj_meta {
            items.push(Item::Dispatch2(&pipes[idx], &pushes[pi], gx, gy, true));
        }
        items.push(Item::Dispatch(&pipes[rn0_pi], &pushes[rn0_i], seq_len as u32));
        for m in lmeta {
            let (qkv_pi, qkvi, qkvgx, qkvgy, rope_pi, rope_i, attn_pi, attn_i, o_pi, oi, ogx, ogy,
                rn_post_pi, rn_post_i, gu_pi, gui, gugx, gugy, swi_pi, swi_i, d_pi, di, dgx, dgy,
                rn_next_pi, rn_next_i) = m;
            items.push(Item::Dispatch2(&pipes[qkv_pi], &pushes[qkvi], qkvgx, qkvgy, true));
            if attn_pi == usize::MAX {
                items.push(Item::Dispatch(&pipes[rope_pi], &pushes[rope_i], 1));
            } else {
                items.push(Item::Dispatch2(&pipes[rope_pi], &pushes[rope_i], (n_q + n_kv) as u32, seq_len as u32, true));
                items.push(Item::Dispatch2(&pipes[attn_pi], &pushes[attn_i], n_q as u32, seq_len as u32, true));
            }
            items.push(Item::Dispatch2(&pipes[o_pi], &pushes[oi], ogx, ogy, true));
            items.push(Item::Dispatch(&pipes[rn_post_pi], &pushes[rn_post_i], seq_len as u32));
            items.push(Item::Dispatch2(&pipes[gu_pi], &pushes[gui], gugx, gugy, true));
            items.push(Item::Dispatch(&pipes[swi_pi], &pushes[swi_i], (seq_len * inter).div_ceil(256) as u32));
            items.push(Item::Dispatch2(&pipes[d_pi], &pushes[di], dgx, dgy, true));
            items.push(Item::Dispatch(&pipes[rn_next_pi], &pushes[rn_next_i], seq_len as u32));
        }
        if seq_len > 1 {
            let last_off = ((seq_len - 1) * hidden * 4) as u64;
            items.push(Item::Copy(hidden_out, last_off, o, 0, (hidden * 4) as u64));
        }
        items.push(Item::Dispatch2(&pipes[h_pi], &pushes[hi], hgx, hgy, true));
        items.push(Item::Dispatch(&pipes[smp_pi], &pushes[smp_i], 1));
    }
    if let Some((api, ai)) = accum_next {
        items.push(Item::Dispatch(&pipes[api], &pushes[ai], (talker_h as u32).div_ceil(256)));
    }

    let rec = gpu.record_items(&items)?;
    Ok((rec, pipes))
}

fn upload_rvq(gpu: &Gpu, rvq: &SplitRvq) -> Result<(Buf, Buf, Buf, Buf, Buf, Buf)> {
    let sem_cb = alloc_f16_from_f32(gpu, &rvq.semantic_codebook)?;
    let mut ac_all = Vec::with_capacity(rvq.acoustic_codebooks.len() * rvq.bins * rvq.rvq_dim);
    for cb in &rvq.acoustic_codebooks {
        ac_all.extend_from_slice(cb);
    }
    let ac_cbs = alloc_f16_from_f32(gpu, &ac_all)?;
    let w_sem = alloc_f16_from_f32(gpu, &rvq.semantic_out_proj.weight)?;
    let b_sem =
        alloc_f32(gpu, rvq.semantic_out_proj.bias.as_deref().unwrap_or(&vec![0.0; rvq.out_dim]))?;
    let w_ac = alloc_f16_from_f32(gpu, &rvq.acoustic_out_proj.weight)?;
    let b_ac =
        alloc_f32(gpu, rvq.acoustic_out_proj.bias.as_deref().unwrap_or(&vec![0.0; rvq.out_dim]))?;
    Ok((sem_cb, ac_cbs, w_sem, b_sem, w_ac, b_ac))
}

fn upload_conv(
    gpu: &Gpu,
    w: &crate::qwen3_tts::weights::Conv1dF32,
    depthwise: bool,
) -> Result<GpuCausalConv> {
    let pad = (w.k - 1) * w.dilation;
    let w_buf = if depthwise {
        alloc_f16_from_f32(gpu, &w.weight)?
    } else {
        // Channel-major layout `[in_c][k][out_c]`: four consecutive output channels form one
        // aligned 8-byte f16 load for the tiled causal conv (OP 25).
        let mut repacked = vec![0.0f32; w.out_c * w.k * w.in_c];
        for o in 0..w.out_c {
            for ic in 0..w.in_c {
                for ki in 0..w.k {
                    repacked[(ic * w.k + ki) * w.out_c + o] = w.weight[(o * w.in_c + ic) * w.k + ki];
                }
            }
        }
        alloc_f16_from_f32(gpu, &repacked)?
    };
    Ok(GpuCausalConv {
        w: w_buf,
        bias: alloc_f32(gpu, &w.bias)?,
        hist: alloc_zero_f32(gpu, (pad * w.in_c).max(1))?,
        hist_tmp: alloc_zero_f32(gpu, (pad * w.in_c).max(1))?,
        in_c: w.in_c,
        out_c: w.out_c,
        k: w.k,
        dilation: w.dilation,
        pad,
        depthwise,
    })
}

fn upload_conv_t(gpu: &Gpu, w: &crate::qwen3_tts::weights::ConvT1dF32) -> Result<GpuConvT> {
    let trim_right = w.k.saturating_sub(w.stride);
    let (carry_in, carry_out) = if trim_right > 0 {
        (
            Some(alloc_zero_f32(gpu, trim_right * w.out_c)?),
            Some(alloc_zero_f32(gpu, trim_right * w.out_c)?),
        )
    } else {
        (None, None)
    };
    // Channel-major layout `[k][in_c][out_c]`: four consecutive output channels form one aligned
    // 8-byte f16 load for the tiled transposed convs (OP 26/27).
    let mut repacked = vec![0.0f32; w.k * w.out_c * w.in_c];
    for ic in 0..w.in_c {
        for o in 0..w.out_c {
            for ki in 0..w.k {
                repacked[(ki * w.in_c + ic) * w.out_c + o] = w.weight[(ic * w.out_c + o) * w.k + ki];
            }
        }
    }
    Ok(GpuConvT {
        w: alloc_f16_from_f32(gpu, &repacked)?,
        bias: alloc_f32(gpu, &w.bias)?,
        carry_in,
        carry_out,
        in_c: w.in_c,
        out_c: w.out_c,
        stride: w.stride,
        trim_right,
    })
}

fn upload_snake(gpu: &Gpu, s: &SnakeBetaParams) -> Result<GpuSnake> {
    Ok(GpuSnake {
        exp_alpha: alloc_f32(gpu, &s.exp_alpha)?,
        inv_beta: alloc_f32(gpu, &s.inv_beta)?,
        c: s.exp_alpha.len(),
    })
}

fn upload_convnext(gpu: &Gpu, c: &crate::qwen3_tts::vocoder::ConvNeXtBlock) -> Result<GpuConvNeXt> {
    Ok(GpuConvNeXt {
        dw: upload_conv(gpu, &c.dwconv.w, true)?,
        ln_w: alloc_f32(gpu, &c.ln_weight)?,
        ln_b: alloc_f32(gpu, &c.ln_bias)?,
        pw1: GpuWeight::from_linear_f16(gpu, &c.pwconv1)?,
        pw2: GpuWeight::from_linear_f16(gpu, &c.pwconv2)?,
        gamma: alloc_f32(gpu, &c.gamma)?,
        dim: c.dim,
    })
}

fn upload_res_unit(
    gpu: &Gpu,
    u: &crate::qwen3_tts::vocoder::DecoderResidualUnit,
) -> Result<GpuResUnit> {
    Ok(GpuResUnit {
        act1: upload_snake(gpu, &u.act1)?,
        conv1: upload_conv(gpu, &u.conv1.w, false)?,
        act2: upload_snake(gpu, &u.act2)?,
        conv2: upload_conv(gpu, &u.conv2.w, false)?,
        dim: u.dim,
    })
}

fn upload_decoder_block(gpu: &Gpu, b: &DecoderBlock) -> Result<GpuDecoderBlock> {
    Ok(GpuDecoderBlock {
        snake: upload_snake(gpu, &b.snake)?,
        up: upload_conv_t(gpu, &b.upsample.w)?,
        units: [
            upload_res_unit(gpu, &b.units[0])?,
            upload_res_unit(gpu, &b.units[1])?,
            upload_res_unit(gpu, &b.units[2])?,
        ],
        in_dim: b.in_dim,
        out_dim: b.out_dim,
    })
}






#[cfg(test)]
mod tests {
    use super::*;

    /// OP 32 advances the Talker decode `FrameState` in place (`pos += 1`, `hist_len = pos`) so a
    /// recorded Talker step can be replayed once per frame without a host write in between. The
    /// other fields must be untouched. Skipped cleanly on hosts without a 32-lane Vulkan GPU.
    #[test]
    fn frame_state_advance_bumps_pos_and_hist() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        if !tts_supported(&gpu) { return Ok(()); }
        let dummy = gpu.alloc(16)?;
        let state = alloc_zero_f32(&gpu, 8)?;
        write_state(&gpu, &state, &FrameState { pos: 7, seq_len: 1, hist_len: 7, tok_id: 5, dst_off: 3, flags: 9, f_scale: 1.5, pad: 0 })?;
        let pipe = compile_op(&gpu, &dummy, TTS_OP_FRAME_ADVANCE, &[&dummy, &dummy, &dummy, &dummy, &dummy, &dummy], Some(&state), 32)?;
        gpu.run_items(&[Item::Dispatch(&pipe, &Pc::default().bytes(), 1)], 1)?;
        let mut back = [0u32; 8];
        gpu.read_buf(&state, bytemuck::cast_slice_mut(&mut back))?;
        assert_eq!((back[0], back[1], back[2]), (8, 1, 8), "pos/seq_len/hist_len: {back:?}");
        assert_eq!(&back[3..], &[5, 3, 9, 0x3FC00000, 0], "other fields must be untouched: {back:?}");
        Ok(())
    }

    /// OP 31 must reproduce `apply_talker_masks` + `sample_logits` on the Talker vocabulary:
    /// greedy argmax exactly (lowest-index tie-break), the `[vocab-1024, vocab)` suppression window
    /// with EOS preserved, the signed repetition penalty applied once per unique id, and seeded
    /// `top_k`/`top_p` draws. Skipped cleanly on hosts without a 32-lane Vulkan GPU.
    #[test]
    fn talker_sampler_matches_host_sampling() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        if !tts_supported(&gpu) { return Ok(()); }
        use crate::qwen3_tts::sampling::{apply_talker_masks, sample_logits, TtsRng, TtsSampleParams};
        let dummy = gpu.alloc(16)?;
        let v = 3072usize;
        let eos = 2150u32;
        let rnd = |seed: u32| -> Vec<f32> {
            (0..v).map(|i| ((((i as u32).wrapping_mul(2654435761)).wrapping_add(seed)) % 2000) as f32 / 250.0 - 4.0).collect()
        };
        let logits_buf = gpu.alloc((v * 4) as u64)?;
        let cfg_buf = gpu.alloc(32)?;
        let rng_buf = alloc_zero_f32(&gpu, 1)?;
        let out_buf = alloc_zero_f32(&gpu, 1)?;
        let rep_buf = alloc_zero_f32(&gpu, 65)?;
        let pipe = compile_op(&gpu, &dummy, TTS_OP_TALKER_SAMPLER, &[&logits_buf, &cfg_buf, &rng_buf, &out_buf, &rep_buf], None, 256)?;
        let cases: &[(&str, TtsSampleParams, Vec<u32>, u32)] = &[
            ("greedy", TtsSampleParams::greedy(), vec![], 0),
            ("greedy+rep", TtsSampleParams::greedy(), vec![3, 3, 7, 2048], 0),
            ("xvec s1", TtsSampleParams::xvec_default(), vec![], 1),
            ("xvec s2+rep", TtsSampleParams::xvec_default(), vec![5, 9, 5, 2150, 2500], 2),
            ("topk64 s3", TtsSampleParams { temperature: 0.9, top_k: 64, top_p: 1.0, repetition_penalty: 1.0, repetition_window: 64 }, vec![], 3),
        ];
        for seed in [11u32, 12, 13] {
            let logits = rnd(seed);
            gpu.write_buf(&logits_buf, bytemuck::cast_slice(&logits))?;
            for (name, params, hist, u) in cases {
                let mut masked = logits.clone();
                apply_talker_masks(&mut masked, eos, hist, params.repetition_penalty, params.repetition_window);
                // Same uniform on both sides: the GPU gets the first draw of this seed.
                let mut rng = TtsRng::new(7 + *u as u64);
                let u_draw = rng.next_f64() as f32;
                let want = sample_logits(&masked, params, &mut rng);
                // The host draws in f64 and the kernel in f32, so with 3072 candidates the uniform can
                // land on a neighbouring weight. Greedy must be exact; sampled mode must pick the same
                // top-1 when the draw lands there and otherwise stay inside the host's top-k set.
                let want_top: Vec<u32> = {
                    let mut c: Vec<(f32, u32)> = masked.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| (v, i as u32)).collect();
                    c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let k = if params.top_k > 0 { params.top_k.min(c.len()) } else { c.len() };
                    c.into_iter().take(k).map(|(_, i)| i).collect()
                };
                let scfg = SampleCfg {
                    inv_temp: if params.temperature <= 0.0 { 0.0 } else { 1.0 / params.temperature },
                    top_k: params.top_k.min(64) as u32,
                    top_p: params.top_p,
                    vocab: v as u32,
                    greedy: u32::from(params.temperature <= 0.0),
                    ..Default::default()
                };
                gpu.write_buf(&cfg_buf, bytes_of(&scfg))?;
                write_f32(&gpu, &rng_buf, &[u_draw])?;
                // Dedup like the engine does, penalty factor in word 64.
                let start = hist.len().saturating_sub(params.repetition_window);
                let mut seen: Vec<u32> = Vec::new();
                for &t in &hist[start..] {
                    if !seen.contains(&t) { seen.push(t); }
                }
                let mut list = [0u32; 65];
                list[0] = seen.len() as u32;
                for (i, t) in seen.iter().enumerate() { list[1 + i] = *t; }
                list[64] = params.repetition_penalty.to_bits();
                gpu.write_buf(&rep_buf, bytemuck::cast_slice(&list))?;
                let pc = Pc { n0: eos, n1: 0, n2: v as u32, ..Default::default() }.bytes();
                gpu.run_items(&[Item::Dispatch(&pipe, &pc, 1)], 1)?;
                let mut got = vec![0u32; 1];
                gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;
                if params.temperature <= 0.0 {
                    assert_eq!(got[0], want, "{name} seed {seed}: gpu {} vs host {}", got[0], want);
                } else {
                    assert!(want_top.contains(&got[0]), "{name} seed {seed}: gpu {} outside host top-k (host drew {})", got[0], want);
                }
            }
        }
        Ok(())
    }

    /// The fused QK-RMSNorm + RoPE + KV write + attention kernel (OP 30) used by the Talker and
    /// Code Predictor decode paths must match the split OP 3 + OP 4 pair bit-for-bit on the real
    /// head geometries (16Q/8KV/128 and 4Q/2KV/64), with and without history or a sliding window.
    /// Skipped cleanly on hosts without a 32-lane Vulkan GPU.
    #[test]
    fn fused_rope_attention_matches_split_kernels() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        if !tts_supported(&gpu) {
            return Ok(());
        }
        let dummy = gpu.alloc(16)?;
        let rnd = |n: usize, seed: u32| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i as u32).wrapping_mul(2654435761)).wrapping_add(seed)) % 2000) as f32 / 1000.0 - 1.0)
                .collect()
        };
        for (nq, nkv, hd, hist, window) in
            [(16usize, 8usize, 128usize, 10usize, 0usize), (16, 8, 128, 0, 0), (16, 8, 128, 10, 4), (4, 2, 64, 5, 0)]
        {
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let qkv = alloc_f32(&gpu, &rnd(q_dim + 2 * kv_dim, 1))?;
            let hist_k: Vec<u16> = rnd(hist * kv_dim, 4).iter().map(|v| f16::from_f32(*v).to_bits()).collect();
            let hist_v: Vec<u16> = rnd(hist * kv_dim, 5).iter().map(|v| f16::from_f32(*v).to_bits()).collect();
            let mut kcs = Vec::new();
            let mut vcs = Vec::new();
            for _ in 0..2 {
                let kc = alloc_zero_f16(&gpu, 64 * kv_dim)?;
                let vc = alloc_zero_f16(&gpu, 64 * kv_dim)?;
                if hist > 0 {
                    gpu.write_buf(&kc, bytemuck::cast_slice(&hist_k))?;
                    gpu.write_buf(&vc, bytemuck::cast_slice(&hist_v))?;
                }
                kcs.push(kc);
                vcs.push(vc);
            }
            let qn = alloc_f32(&gpu, &rnd(hd, 2))?;
            let kn = alloc_f32(&gpu, &rnd(hd, 3))?;
            let q = alloc_zero_f32(&gpu, q_dim)?;
            let ao0 = alloc_zero_f32(&gpu, q_dim)?;
            let ao1 = alloc_zero_f32(&gpu, q_dim)?;
            let state = alloc_zero_f32(&gpu, 8)?;
            write_state(&gpu, &state, &FrameState {
                pos: hist as u32, seq_len: 1, hist_len: hist as u32, ..Default::default()
            })?;
            let p3 = compile_op(&gpu, &dummy, TTS_OP_QK_NORM_ROPE_KV, &[&qkv, &q, &qn, &kn, &kcs[0], &vcs[0]], Some(&state), 32)?;
            let pc3 = Pc { n0: nq as u32, n1: nkv as u32, n2: hd as u32, n3: 1, n4: 1, n5: 64, f0: 1e-6, f1: 1e6, ..Default::default() }.bytes();
            let p4 = compile_op(&gpu, &dummy, TTS_OP_ATTN, &[&q, &kcs[0], &vcs[0], &ao0], Some(&state), 32)?;
            let pc4 = Pc { n0: nq as u32, n1: nkv as u32, n2: hd as u32, n3: 1, n4: window as u32, f0: 1.0 / (hd as f32).sqrt(), ..Default::default() }.bytes();
            gpu.run_items(&[
                Item::Dispatch2(&p3, &pc3, (nq + nkv) as u32, 1, false),
                Item::Dispatch2(&p4, &pc4, nq as u32, 1, true),
            ], 1)?;
            let p30 = compile_op(&gpu, &dummy, TTS_OP_ROPE_ATTN_FUSED, &[&qkv, &kcs[1], &vcs[1], &ao1, &qn, &kn], Some(&state), (32 * (nq + nkv)) as u32)?;
            let pc30 = Pc { n0: nq as u32, n1: nkv as u32, n2: hd as u32, n3: 1, n4: window as u32, n5: 64, f0: 1e-6, f1: 1e6, ..Default::default() }.bytes();
            gpu.run_items(&[Item::Dispatch(&p30, &pc30, 1)], 1)?;
            let mut a = vec![0f32; q_dim];
            let mut b = vec![0f32; q_dim];
            read_f32(&gpu, &ao0, &mut a)?;
            read_f32(&gpu, &ao1, &mut b)?;
            let md = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(md <= 1e-6, "fused rope+attn diverged (nq={nq} hd={hd} hist={hist} win={window}): {md}");
            let mut ka = vec![0u16; 64 * kv_dim];
            let mut kb = vec![0u16; 64 * kv_dim];
            gpu.read_buf(&kcs[0], bytemuck::cast_slice_mut(&mut ka))?;
            gpu.read_buf(&kcs[1], bytemuck::cast_slice_mut(&mut kb))?;
            assert_eq!(ka, kb, "fused KV write diverged (nq={nq} hd={hd})");
        }
        Ok(())
    }
}
