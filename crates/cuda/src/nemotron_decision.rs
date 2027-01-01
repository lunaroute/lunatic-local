//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`/`sm_121a` Blackwell) forward-pass
//! engine for **NVIDIA Nemotron 3.5 Decision 8B** (`mistral3` bidirectional decision encoder).
//!
//! Features:
//! - Blackwell `QMMA.SF.16832` (`MXFP8` on `Q8_0` and `W4A8-MXFP8` on `NVFP4`, with in-register
//!   4-bit unpack at small `m` and zero-ALU pre-unpacked `MXFP8` at large `m`, bit-identical
//!   across `m` with `(N, K)`-only `split_k` so `BAT = 0.00000000` holds across all batch sizes;
//!   `LUNATIC_NO_ND_MXFP8=1` opts out to `IMMA32` `launch_prequant_bat_invariant`)
//! - Fused `pplx_res_add_rmsnorm_mxfp8` (with BF16 intra-forward `d_h`, `LUNATIC_NO_BF16_H=1`
//!   opt-out) + fused `[2 * n_ff, e]` `w_gate_up` + `pplx_swiglu_bf16[_mxfp8]` + BF16
//!   `d_sub`/`d_gate_up`/`d_q`/`d_k`/`d_v`
//! - Exact YaRN Normal RoPE + Llama-4 per-position query temperature scaling (`nd_rope_qk_f16`)
//! - Bidirectional Multi-Segment Tensor-Core FlashAttention-2 (`nd_seg_fa_hmma_d128`, `BQ=64, BK=32`)
//! - Full final-layer readout pruning (`prune_last`: K/V over `n_tok`, Q/FA2/O/MLP over `n_readout`
//!   only; `LUNATIC_NO_ND_PRUNE_LAST=1` opt-out)
//! - Label-only readout dot product (`read_decision_output_rows`, zero full-vocab projection!)

use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use model::nemotron_decision::{
    read_decision_output_rows, yarn_inv_freqs, DecisionSegment, NemotronDecisionConfig,
};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::time::Instant;

use crate::cohere_asr::{alloc_buf, resolve_asr_device, upload_f32_buf};
use crate::params::{AsrOpArgs, FlintElemArgs, QscLinearArgs, QscQuantXArgs};
use crate::pplx_decider::{Bf16Linear, DeciderLinear, W8A8Linear};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Sm, Stream,
};

/// Token-batch threshold above which `NVFP4` projections switch from in-kernel 4-bit unpack
/// (`qsc_gemm_imma32_nvfp4_mxfp8_rep_128x128_sm120`) to the pre-unpacked `MXFP8` shadow
/// (`qsc_gemm_mxfp8_w8a8_rep_128x128_sm120`). Pre-unpacked wins even at `m = 141` on GB10;
/// both compute the identical `E4M3 x E4M3` product (`BAT = 0.00000000`).
const DEFAULT_NVFP4_UNPACK_MIN_M: usize = 1;

fn dequant_gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = g.tensor_bytes(name)?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    let mut out = vec![0u16; rows * cols];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(chunk * cols).enumerate() {
            let r0 = ti * chunk;
            let r_cnt = dst_chunk.len() / cols;
            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                for i in 0..r_cnt {
                    let r = r0 + i;
                    dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut f32_row);
                    let dst = &mut dst_chunk[i * cols..(i + 1) * cols];
                    if scale != 1.0 {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j] * scale).to_bits();
                        }
                    } else {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j]).to_bits();
                        }
                    }
                }
            });
        }
    });
    Ok(bytemuck::cast_slice(&out).to_vec())
}

fn upload_qsc_full(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str) -> Result<QscLinear> {
    let sc_f32 = model::flint::read_weight_scale_scalar(g, name)?;
    let opt = if (sc_f32 - 1.0).abs() > 1e-7 { Some(sc_f32) } else { None };
    QscLinear::upload_full(ctx, sc, name, opt, true)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    if scale != 1.0 {
        for v in &mut out {
            *v *= scale;
        }
    }
    Ok(out)
}

fn upload_f32_dev(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, (data.len() * 4).max(16))?;
    if !data.is_empty() {
        b.write(0, bytemuck::cast_slice(data))?;
    }
    Ok(b)
}

enum NdGateUp {
    Fused(DeciderLinear),
    Split(DeciderLinear, DeciderLinear),
}

struct NdLayerCuda {
    attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    w_q: DeciderLinear,
    w_k: DeciderLinear,
    w_v: DeciderLinear,
    w_o: DeciderLinear,
    w_gate_up: NdGateUp,
    w_down: DeciderLinear,
}

impl NdLayerCuda {
    fn for_each_qsc_mut(&mut self, mut f: impl FnMut(&mut QscLinear) -> Result<()>) -> Result<()> {
        let mut g = |w: &mut DeciderLinear| -> Result<()> {
            if let Some(q) = w.as_qsc_mut() {
                f(q)?;
            }
            Ok(())
        };
        g(&mut self.w_q)?;
        g(&mut self.w_k)?;
        g(&mut self.w_v)?;
        g(&mut self.w_o)?;
        match &mut self.w_gate_up {
            NdGateUp::Fused(w) => g(w)?,
            NdGateUp::Split(wg, wu) => {
                g(wg)?;
                g(wu)?;
            }
        }
        g(&mut self.w_down)
    }

    fn all_qsc(&self, mut p: impl FnMut(&QscLinear) -> bool) -> bool {
        let mut g = |w: &DeciderLinear| w.as_qsc().map_or(false, &mut p);
        let gu_ok = match &self.w_gate_up {
            NdGateUp::Fused(w) => g(w),
            NdGateUp::Split(wg, wu) => g(wg) && g(wu),
        };
        g(&self.w_q) && g(&self.w_k) && g(&self.w_v) && g(&self.w_o) && gu_ok && g(&self.w_down)
    }
}

#[derive(Clone, Copy)]
struct NdInputs {
    bf16: u64,
    q8: u64,
    ds: u64,
    fp8: u64,
    ue8: u64,
}

struct NdScratch {
    cap_tok: usize,
    cap_segs: usize,
    cap_readout: usize,
    d_tokens: DeviceBuffer,
    d_pos_and_inv: DeviceBuffer,      // [cap_tok u32 (aligned 256) | half_rot f32]
    inv_freq_byte_off: usize,
    d_pos_last_and_inv: DeviceBuffer, // [cap_readout u32 (aligned 256) | half_rot f32]
    pos_last_inv_off: usize,
    d_segs: DeviceBuffer,
    d_segs_last: DeviceBuffer,
    d_prune_pos: DeviceBuffer,
    d_readout_pos: DeviceBuffer,
    d_readout_out: DeviceBuffer,
    d_h: DeviceBuffer,
    d_sub: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_x_fp8: Option<DeviceBuffer>,
    d_x_ue8: Option<DeviceBuffer>,
    d_q_bf16: DeviceBuffer,
    d_k_bf16: DeviceBuffer,
    d_v_bf16: DeviceBuffer,
    d_q_f16: DeviceBuffer,
    d_k_f16: DeviceBuffer,
    d_v_f16: DeviceBuffer,
    d_attn_f32: DeviceBuffer,
    d_gate_up: DeviceBuffer,
    d_sw_bf16: DeviceBuffer,
    d_sw_q8: DeviceBuffer,
    d_sw_ds: DeviceBuffer,
    d_splitk: DeviceBuffer,
}

impl NdScratch {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        ctx: &Context,
        cfg: &NemotronDecisionConfig,
        inv_freqs: &[f32],
        cap_tok: usize,
        cap_segs: usize,
        cap_readout: usize,
        all_mxfp8: bool,
        all_bf16: bool,
        all_w8a8: bool,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let qd = cfg.q_dim() as usize;
        let kvd = cfg.kv_dim() as usize;
        let ff = cfg.n_ff as usize;
        let a = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(64).next_multiple_of(256));

        let inv_freq_byte_off = (cap_tok * 4).next_multiple_of(256);
        let d_pos_and_inv = a(inv_freq_byte_off + inv_freqs.len() * 4)?;
        if !inv_freqs.is_empty() {
            d_pos_and_inv.write(inv_freq_byte_off, bytemuck::cast_slice(inv_freqs))?;
        }
        let pos_last_inv_off = (cap_readout * 4).next_multiple_of(256);
        let d_pos_last_and_inv = a(pos_last_inv_off + inv_freqs.len() * 4)?;
        if !inv_freqs.is_empty() {
            d_pos_last_and_inv.write(pos_last_inv_off, bytemuck::cast_slice(inv_freqs))?;
        }

        let max_act_dim = e.max(qd).max(ff);
        let m_pad8 = (cap_tok + 7) & !7;
        let (d_x_fp8, d_x_ue8) = if all_mxfp8 {
            (Some(a(m_pad8 * max_act_dim)?), Some(a(m_pad8 * (max_act_dim / 16))?))
        } else {
            (None, None)
        };
        // `all_mxfp8` (Blackwell) and `all_bf16` (Ampere) use `split_k = 1`; `all_w8a8` only uses
        // exact `int32` Split-K on small-M under-occupied grids (<= 64 MiB, `BAT = 0.00000000`).
        let sk_bytes = if all_mxfp8 || all_bf16 {
            256
        } else if all_w8a8 {
            cap_tok.min(512) * 128 * 1024
        } else {
            cap_tok * (e.max(qd) * 8).max(ff * 2) * 4
        };
        Ok(Self {
            cap_tok,
            cap_segs,
            cap_readout,
            d_tokens: a(cap_tok * 4)?,
            d_pos_and_inv,
            inv_freq_byte_off,
            d_pos_last_and_inv,
            pos_last_inv_off,
            d_segs: a(cap_segs * 32)?,
            d_segs_last: a(cap_readout * 32)?,
            d_prune_pos: a(cap_readout * 4)?,
            d_readout_pos: a(cap_readout * 4)?,
            d_readout_out: a(cap_readout * e * 4)?,
            d_h: a(cap_tok * e * 4)?,
            d_sub: a(cap_tok * e * 2)?,
            d_xn_bf16: a(cap_tok * max_act_dim * 2)?,
            d_xn_q8: a(cap_tok * max_act_dim)?,
            d_xn_ds: a(cap_tok * (max_act_dim / 16) * 8)?,
            d_x_fp8,
            d_x_ue8,
            d_q_bf16: a(cap_tok * qd * 2)?,
            d_k_bf16: a(cap_tok * kvd * 2)?,
            d_v_bf16: a(cap_tok * kvd * 2)?,
            d_q_f16: a(cap_tok * qd * 2)?,
            d_k_f16: a(cap_tok * kvd * 2)?,
            d_v_f16: a(cap_tok * kvd * 2)?,
            d_attn_f32: a(cap_tok * qd * 4)?,
            d_gate_up: a(cap_tok * 2 * ff * 2)?,
            d_sw_bf16: a(cap_tok * ff * 2)?,
            d_sw_q8: a(cap_tok * ff)?,
            d_sw_ds: a(cap_tok * (ff / 16) * 8)?,
            d_splitk: a(sk_bytes)?,
        })
    }
}

pub struct NemotronDecisionCuda {
    pub cfg: NemotronDecisionConfig,
    pub device_name: String,
    pub label_token_ids: Vec<u32>,
    pub label_weights_f32: Vec<f32>,

    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    embed_w: MemBuffer,
    out_norm: DeviceBuffer,
    layers: Vec<NdLayerCuda>,
    all_mxfp8: bool,
    all_bf16: bool,
    all_w8a8: bool,
    all_scalar: bool,
    nvfp4_unpack_min_m: usize,
    inv_freqs: Vec<f32>,
    yarn_attn_factor: f32,
    scratch: NdScratch,
    _keep: Vec<DeviceBuffer>,
}

impl NemotronDecisionCuda {
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        label_token_ids: Vec<u32>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let device_name = dev.name()?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let vram_baseline_free = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = NemotronDecisionConfig::from_gguf(g)?;
        ensure!(
            cfg.head_dim == 128,
            "NemotronDecisionCuda currently expects head_dim == 128, got {}",
            cfg.head_dim
        );
        ensure!(cfg.n_embd % 32 == 0 && cfg.n_ff % 32 == 0, "n_embd and n_ff must be multiples of 32");
        let e = cfg.n_embd as usize;
        let ff = cfg.n_ff as usize;

        let label_weights_f32 = read_decision_output_rows(g, &cfg, &label_token_ids)?;
        let (inv_freqs, yarn_attn_factor) = yarn_inv_freqs(&cfg);

        // Embedding table in VRAM if roomy, otherwise portable host-mapped pinned RAM
        let emb_bf = dequant_gguf_2d_bf16(g, "token_embd.weight")?;
        let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bf)?;
        let out_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, "output_norm.weight")?)?;

        // On Ampere / Ada (`sm_86`/`sm_89`):
        // - Default: lossless `BF16` `HMMA.16816` (`14.06 GiB`, `cos = 0.999996`, `BAT = 0.0`,
        //   `LUNATIC_NO_ND_BF16=1` opts out to `4.61 GiB` `QscLinear`).
        // - Opt-in `LUNATIC_ND_W8A8=1`: folded-RMSNorm `W8A8` `IMMA.16832` (`7.4 GiB`, `~2.7x` faster,
        //   `BAT = 0.0`, slight activation-outlier drift `cos ~0.9974` on Mistral-3).
        let all_w8a8 = if sm.has_imma_s8()
            && !sm.has_nvfp4_hw()
            && crate::runner::env_flag("LUNATIC_ND_W8A8")
        {
            let mut w8_bytes = 0usize;
            let mut all_k64 = true;
            let mut any_quant = false;
            let mut inspect = |name: &str| {
                if let Some(t) = g.tensors.iter().find(|t| t.name == name) {
                    let c = t.dims[0] as usize;
                    let r = t.dims.get(1).copied().unwrap_or(1) as usize;
                    if (c & 63) != 0 {
                        all_k64 = false;
                    }
                    w8_bytes += r * c + r * 4;
                    if let Some(canon) = t.ty.and_then(Canonical::from_ggml) {
                        if !matches!(canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                            any_quant = true;
                        }
                    }
                }
            };
            for il in 0..cfg.n_layer {
                let pfx = |s: &str| format!("blk.{il}.{s}");
                inspect(&pfx("attn_q.weight"));
                inspect(&pfx("attn_k.weight"));
                inspect(&pfx("attn_v.weight"));
                inspect(&pfx("attn_output.weight"));
                inspect(&pfx("ffn_gate.weight"));
                inspect(&pfx("ffn_up.weight"));
                inspect(&pfx("ffn_down.weight"));
            }
            let force_w8 = crate::runner::env_flag("LUNATIC_DECIDER_W8A8");
            all_k64 && (any_quant || force_w8) && w8_bytes > 0 && vram_baseline_free > w8_bytes + (2usize << 30)
        } else {
            false
        };
        let all_bf16 = if !all_w8a8
            && sm.has_imma_s8()
            && !sm.has_nvfp4_hw()
            && !crate::runner::env_flag("LUNATIC_NO_ND_BF16")
            && !crate::runner::env_flag("LUNATIC_NO_DECIDER_BF16")
        {
            let mut bf_bytes = 0usize;
            let mut all_k32 = true;
            let mut inspect = |name: &str| {
                if let Some(t) = g.tensors.iter().find(|t| t.name == name) {
                    let c = t.dims[0] as usize;
                    let r = t.dims.get(1).copied().unwrap_or(1) as usize;
                    if (c & 31) != 0 {
                        all_k32 = false;
                    }
                    bf_bytes += r * c * 2;
                }
            };
            for il in 0..cfg.n_layer {
                let pfx = |s: &str| format!("blk.{il}.{s}");
                inspect(&pfx("attn_q.weight"));
                inspect(&pfx("attn_k.weight"));
                inspect(&pfx("attn_v.weight"));
                inspect(&pfx("attn_output.weight"));
                inspect(&pfx("ffn_gate.weight"));
                inspect(&pfx("ffn_up.weight"));
                inspect(&pfx("ffn_down.weight"));
            }
            all_k32 && bf_bytes > 0 && vram_baseline_free > bf_bytes + (2usize << 30)
        } else {
            false
        };

        let load_lin = |name: &str, fold_norm: Option<&[f32]>| -> Result<DeciderLinear> {
            if all_w8a8 {
                Ok(DeciderLinear::W8A8(W8A8Linear::upload_from_gguf(&ctx, g, name, fold_norm)?))
            } else if all_bf16 {
                Ok(DeciderLinear::Bf16(Bf16Linear::upload_from_gguf(&ctx, g, name)?))
            } else {
                Ok(DeciderLinear::Qsc(upload_qsc_full(&ctx, g, sc, name)?))
            }
        };

        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm_v = dequant_gguf_f32(g, &pfx("attn_norm.weight"))?;
            let ffn_norm_v = dequant_gguf_f32(g, &pfx("ffn_norm.weight"))?;
            let an_fold = if all_w8a8 { Some(attn_norm_v.as_slice()) } else { None };
            let fn_fold = if all_w8a8 { Some(ffn_norm_v.as_slice()) } else { None };
            let gate_name = pfx("ffn_gate.weight");
            let up_name = pfx("ffn_up.weight");
            let w_gate_up = if all_w8a8 {
                NdGateUp::Fused(DeciderLinear::W8A8(W8A8Linear::upload_merged_from_gguf(
                    &ctx,
                    g,
                    &[&gate_name, &up_name],
                    fn_fold,
                )?))
            } else if all_bf16 {
                NdGateUp::Fused(DeciderLinear::Bf16(Bf16Linear::upload_merged_from_gguf(
                    &ctx,
                    g,
                    &[&gate_name, &up_name],
                )?))
            } else {
                let gate_sc = model::flint::read_weight_scale_scalar(g, &gate_name)?;
                let up_sc = model::flint::read_weight_scale_scalar(g, &up_name)?;
                if (gate_sc - up_sc).abs() <= 1e-7 {
                    match QscLinear::upload_merged_row_ranges(
                        &ctx,
                        sc,
                        &[(&gate_name, &[(0, ff)]), (&up_name, &[(0, ff)])],
                        e,
                        if (gate_sc - 1.0).abs() > 1e-7 { Some(gate_sc) } else { None },
                        true,
                    )? {
                        Some(w) => NdGateUp::Fused(DeciderLinear::Qsc(w)),
                        None => NdGateUp::Split(load_lin(&gate_name, None)?, load_lin(&up_name, None)?),
                    }
                } else {
                    NdGateUp::Split(load_lin(&gate_name, None)?, load_lin(&up_name, None)?)
                }
            };
            layers.push(NdLayerCuda {
                attn_norm: upload_f32_dev(&ctx, &attn_norm_v)?,
                ffn_norm: upload_f32_dev(&ctx, &ffn_norm_v)?,
                w_q: load_lin(&pfx("attn_q.weight"), an_fold)?,
                w_k: load_lin(&pfx("attn_k.weight"), an_fold)?,
                w_v: load_lin(&pfx("attn_v.weight"), an_fold)?,
                w_o: load_lin(&pfx("attn_output.weight"), None)?,
                w_gate_up,
                w_down: load_lin(&pfx("ffn_down.weight"), None)?,
            });
        }

        // On Blackwell (`sm_120a`/`sm_121a`), if every projection is `Q8_0` or `NVFP4` (16-row /
        // 64-col aligned), repack into native `QMMA.SF.16832` MXFP8 (`Q8_0` -> MXFP8 shadow;
        // `NVFP4` -> `nvfp4_rep_sm120` + optional pre-unpacked MXFP8 shadow when VRAM headroom
        // permits). Preserves exact `BAT = 0.00000000` invariance across all `m`!
        let eligible_mxfp8 = !all_bf16
            && !all_w8a8
            && sm.has_nvfp4_hw()
            && !crate::runner::env_flag("LUNATIC_NO_ND_MXFP8")
            && (e & 63) == 0
            && (ff & 63) == 0
            && layers.iter().all(|l| {
                l.all_qsc(|w| {
                    matches!(w.canonical, Canonical::Q8 | Canonical::Nvfp4)
                        && (w.rows & 15) == 0
                        && (w.cols & 63) == 0
                })
            });
        let nvfp4_unpack_min_m = std::env::var("LUNATIC_ND_NVFP4_UNPACK_MIN_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_NVFP4_UNPACK_MIN_M);
        let mut all_mxfp8 = false;
        let mut n_nvfp4_rep = 0usize;
        let mut n_q8_mxfp8 = 0usize;
        if eligible_mxfp8 {
            let mut q8_shadow_bytes = 0usize;
            let mut nvfp4_shadow_bytes = 0usize;
            for lyr in &mut layers {
                lyr.for_each_qsc_mut(|w| {
                    let b = w.rows * w.cols + (w.rows / 16) * (w.cols / 64) * 64;
                    match w.canonical {
                        Canonical::Q8 => q8_shadow_bytes += b,
                        Canonical::Nvfp4 => nvfp4_shadow_bytes += b,
                        _ => {}
                    }
                    Ok(())
                })?;
            }
            let free_now = ctx
                .memory_for_slots()
                .ok()
                .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
            if free_now > q8_shadow_bytes + (3usize << 30) {
                let unpack_nvfp4 = nvfp4_unpack_min_m > 0
                    && free_now > q8_shadow_bytes + nvfp4_shadow_bytes + (4usize << 30);
                for lyr in &mut layers {
                    lyr.for_each_qsc_mut(|w| {
                        match w.canonical {
                            Canonical::Q8 => {
                                if w.enable_mxfp8_q8_sm120(&ctx, &kernels, &stream)? {
                                    n_q8_mxfp8 += 1;
                                }
                            }
                            Canonical::Nvfp4 => {
                                let ok = if unpack_nvfp4 {
                                    w.enable_nvfp4_mxfp8_sm120(&ctx, &kernels, &stream)?
                                } else {
                                    w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?
                                };
                                if ok {
                                    n_nvfp4_rep += 1;
                                }
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                }
                all_mxfp8 = layers
                    .iter()
                    .all(|l| l.all_qsc(|w| w.mxfp8_q8_sm120.is_some() || w.nvfp4_rep_sm120));
            }
        }
        let all_scalar = !all_w8a8
            && (all_bf16
                || layers.iter().all(|l| {
                    l.all_qsc(|w| matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32))
                }));

        let scratch = NdScratch::alloc(&ctx, &cfg, &inv_freqs, 1024, 64, 64, all_mxfp8, all_bf16, all_w8a8)?;
        let mut _keep = Vec::new();
        let _ = alloc_buf(&mut _keep, &ctx, 64)?;
        let _ = upload_f32_buf(&mut _keep, &ctx, &inv_freqs)?;

        let free_now = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let used_mib = vram_baseline_free.saturating_sub(free_now) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "NemotronDecisionCuda loaded ({device_name} {}): {}L mistral3 bidirectional (E={}, {}H/{}KV×{}D, labels={}{}) {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(),
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_head,
            cfg.n_kv,
            cfg.head_dim,
            label_token_ids.len(),
            if all_w8a8 {
                ", W8A8 IMMA32".to_string()
            } else if all_bf16 {
                ", BF16 HMMA".to_string()
            } else if all_mxfp8 {
                format!(", MXFP8 q8={n_q8_mxfp8} nvfp4={n_nvfp4_rep}")
            } else {
                String::new()
            },
            used_mib,
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg,
            device_name,
            label_token_ids,
            label_weights_f32,
            ctx,
            stream,
            kernels,
            embed_w,
            out_norm,
            layers,
            all_mxfp8,
            all_bf16,
            all_w8a8,
            all_scalar,
            nvfp4_unpack_min_m,
            inv_freqs,
            yarn_attn_factor,
            scratch,
            _keep,
        })
    }

    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        label_token_ids: Vec<u32>,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let dev = resolve_asr_device(device_ordinal)?;
        Self::open_on_device(dev, g, sc, label_token_ids)
    }

    pub fn backend_summary(&self) -> String {
        if self.all_w8a8 {
            format!("cuda TP=1 ({}), nemotron-decision bidirectional (W8A8)", self.device_name)
        } else if self.all_bf16 {
            format!("cuda TP=1 ({}), nemotron-decision bidirectional (BF16 HMMA)", self.device_name)
        } else if self.all_mxfp8 {
            format!("cuda TP=1 ({}), nemotron-decision bidirectional (MXFP8)", self.device_name)
        } else {
            format!("cuda TP=1 ({}), nemotron-decision bidirectional", self.device_name)
        }
    }

    fn quant_mxfp8(&self, x_bf16: u64, m: usize, cols: usize) -> Result<(u64, u64)> {
        let fp8 = self.scratch.d_x_fp8.as_ref().context("missing d_x_fp8")?.ptr();
        let ue8 = self.scratch.d_x_ue8.as_ref().context("missing d_x_ue8")?.ptr();
        let m_pad8 = (m + 7) & !7;
        let mut qa = QscQuantXArgs {
            x_bf16,
            x_q8: fp8,
            x_ds: ue8,
            rows: m as i32,
            cols: cols as i32,
        };
        let q_threads = if cols > 16_384 { 512u32 } else { 256u32 };
        unsafe {
            self.kernels.launch(
                "qsc_quant_x_mxfp8_sm120",
                &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &self.stream),
                &mut qa,
            )?;
        }
        Ok((fp8, ue8))
    }

    fn quant_w8a8(&self, x_bf16: u64, out_i8: u64, out_scale: u64, m: usize, cols: usize) -> Result<()> {
        let tpb: u32 = if cols >= 2048 { 512 } else { 256 };
        let mut qa = AsrOpArgs {
            b0: x_bf16,
            b1: out_i8,
            b2: out_scale,
            a0: m as u32,
            a1: cols as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "pplx_quant_bf16_to_w8a8",
                &LaunchConfig::new([m as u32, 1, 1], [tpb, 1, 1], &self.stream),
                &mut qa,
            )?;
        }
        Ok(())
    }

    /// Launch one batch-invariant projection: on Ampere `all_w8a8`, uses folded-norm `IMMA.16832`
    /// with exact `int32` Split-K (`BAT = 0.00000000`); on Ampere `all_bf16`, uses lossless
    /// `HMMA.16816` with `split_k = 1`; on Blackwell `all_mxfp8`, uses `QMMA.SF.16832`.
    fn launch_lin(&self, w_lin: &DeciderLinear, x: NdInputs, out: u64, m: usize, mode: i32) -> Result<()> {
        let sk_buf = Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()));
        let w = match w_lin {
            DeciderLinear::Bf16(bf) => {
                return bf.launch(&self.kernels, &self.stream, x.bf16, out, m, mode, sk_buf, false);
            }
            DeciderLinear::W8A8(w8) => {
                return w8.launch(&self.kernels, &self.stream, x.q8, x.ds, out, m, mode, sk_buf);
            }
            DeciderLinear::Qsc(q) => q,
        };
        if self.all_mxfp8 && x.fp8 != 0 {
            let gn = (w.rows as u32).div_ceil(128);
            let gm = (m as u32).div_ceil(128);
            // Fixed `split_k = 1` across all projections: eliminates `qsc_splitk_reduce_f32`
            // (~90 ms on long batches) and guarantees exact `BAT = 0.00000000` at every `m`.
            let use_preunpacked = match (&w.mxfp8_q8_sm120, w.nvfp4_rep_sm120) {
                (Some(_), false) => true,
                (Some(_), true) => self.nvfp4_unpack_min_m > 0 && m >= self.nvfp4_unpack_min_m,
                (None, true) => false,
                (None, false) => false,
            };
            if use_preunpacked {
                let (w_fp8, ws_ue8) = w.mxfp8_q8_sm120.as_ref().unwrap();
                let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") { 0 } else { 0x10000 };
                let mut ga = QscLinearArgs {
                    codes: w_fp8.ptr(),
                    params: ws_ue8.ptr(),
                    x: x.fp8,
                    x_q8_ds: x.ue8,
                    tensor_sc: w.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out,
                    m: m as i32,
                    n: w.rows as i32,
                    k: w.cols as i32,
                    fmt: w.fmt,
                    mode: mode | (1 << 8) | l2_swizzle,
                    softcap: 0.0,
                    unpadded_n: 0,
                    x_is_q8: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                        &LaunchConfig::new([gm, gn, 1], [256, 1, 1], &self.stream),
                        &mut ga,
                    )?;
                }
            } else if w.nvfp4_rep_sm120 {
                let mut ga = QscLinearArgs {
                    codes: w.codes.ptr(),
                    params: w.params.as_ref().map_or(0, DeviceBuffer::ptr),
                    x: x.fp8,
                    x_q8_ds: x.ue8,
                    tensor_sc: w.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out,
                    m: m as i32,
                    n: w.rows as i32,
                    k: w.cols as i32,
                    fmt: w.fmt,
                    mode: mode | (1 << 8),
                    softcap: 0.0,
                    unpadded_n: 0,
                    x_is_q8: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "qsc_gemm_imma32_nvfp4_mxfp8_rep_128x128_sm120",
                        &LaunchConfig::new([gm, gn, 1], [256, 1, 1], &self.stream),
                        &mut ga,
                    )?;
                }
            }
            return Ok(());
        }
        w.launch_prequant_bat_invariant(
            &self.kernels,
            &self.stream,
            x.bf16,
            x.q8,
            x.ds,
            out,
            m,
            mode,
            sk_buf,
        )
    }

    pub fn eval_readout_hidden(
        &mut self,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let n_tok = input_ids.len();
        let n_segs = segments.len();
        let n_readout = readout_positions.len();
        ensure!(n_tok > 0 && n_segs > 0 && n_readout > 0, "empty decision batch");
        ensure!(position_ids.len() == n_tok, "position_ids len mismatch");

        self.ctx.bind()?;
        if n_tok > self.scratch.cap_tok
            || n_segs > self.scratch.cap_segs
            || n_readout > self.scratch.cap_readout
        {
            let new_tok = n_tok.max(self.scratch.cap_tok).next_multiple_of(512);
            let new_segs = n_segs.max(self.scratch.cap_segs).next_multiple_of(32);
            let new_ro = n_readout.max(self.scratch.cap_readout).next_multiple_of(32);
            self.scratch = NdScratch::alloc(&self.ctx, &self.cfg, &self.inv_freqs, new_tok, new_segs, new_ro, self.all_mxfp8, self.all_bf16, self.all_w8a8)?;
        }

        let e = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let qd = nh * hd;
        let ff = self.cfg.n_ff as usize;
        let eps = self.cfg.rms_eps;
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        let prune_last = n_readout < n_tok && !crate::runner::env_flag("LUNATIC_NO_ND_PRUNE_LAST");
        let bf16_h = (self.all_mxfp8 || self.all_w8a8) && (e & 63) == 0 && !crate::runner::env_flag("LUNATIC_NO_BF16_H");

        let max_seg_q = segments
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start))
            .max()
            .unwrap_or(0);
        let max_q_tiles = max_seg_q.div_ceil(64).max(1);

        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(input_ids), &self.stream)?;
        self.scratch.d_pos_and_inv.write_async(0, bytemuck::cast_slice(position_ids), &self.stream)?;
        self.scratch.d_segs.write_async(0, bytemuck::cast_slice(segments), &self.stream)?;
        if prune_last {
            self.scratch.d_prune_pos.write_async(0, bytemuck::cast_slice(readout_positions), &self.stream)?;
            let compacted: Vec<u32> = (0..n_readout as u32).collect();
            self.scratch.d_readout_pos.write_async(0, bytemuck::cast_slice(&compacted), &self.stream)?;
            let pos_last: Vec<u32> = readout_positions.iter().map(|&r| position_ids[r as usize]).collect();
            self.scratch.d_pos_last_and_inv.write_async(0, bytemuck::cast_slice(&pos_last), &self.stream)?;
            let mut segs_last = Vec::with_capacity(n_readout);
            for (ri, &rpos) in readout_positions.iter().enumerate() {
                let owner = segments
                    .iter()
                    .find(|sg| rpos >= sg.q_start && rpos < sg.q_end)
                    .copied()
                    .unwrap_or_else(|| DecisionSegment::new(0, 1, 0, n_tok as u32, 0, 0));
                segs_last.push(DecisionSegment::new(
                    ri as u32,
                    (ri + 1) as u32,
                    owner.k0_start,
                    owner.k0_end,
                    owner.k1_start,
                    owner.k1_end,
                ));
            }
            self.scratch.d_segs_last.write_async(0, bytemuck::cast_slice(&segs_last), &self.stream)?;
        } else {
            self.scratch.d_readout_pos.write_async(0, bytemuck::cast_slice(readout_positions), &self.stream)?;
        }

        // 0. Embedding lookup -> d_h (BF16 when `bf16_h`, else F32)
        let mut emb = AsrOpArgs {
            b0: self.scratch.d_tokens.ptr(),
            b1: self.embed_w.ptr(),
            b2: self.scratch.d_h.ptr(),
            a0: e as u32,
            a1: u32::from(bf16_h),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "pplx_embed_lookup",
                &LaunchConfig::new([n_tok as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut emb,
            )?;
        }

        let res_norm = |h: u64, sub_in: u64, norm_w: u64, m: usize, flags: i32, write_out: bool, h_is_bf16: bool| -> Result<NdInputs> {
            if self.all_w8a8 {
                let (i8_ptr, sc_ptr) = if write_out {
                    (self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr())
                } else {
                    (0, 0)
                };
                let tpb: u32 = if e >= 2048 { 512 } else { 256 };
                let mut fbits = flags as u32;
                if h_is_bf16 {
                    fbits |= 4;
                }
                if !write_out {
                    fbits |= 8;
                }
                let mut ra = AsrOpArgs {
                    b0: h,
                    b1: sub_in,
                    b2: 0, // `attn_norm` / `ffn_norm` folded into W8A8 weights!
                    b3: i8_ptr,
                    b4: sc_ptr,
                    a0: m as u32,
                    a1: e as u32,
                    a2: fbits,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_res_add_rmsnorm_w8a8",
                        &LaunchConfig::new([m as u32, 1, 1], [tpb, 1, 1], &self.stream),
                        &mut ra,
                    )?;
                }
                return Ok(NdInputs { bf16: 0, q8: i8_ptr, ds: sc_ptr, fp8: 0, ue8: 0 });
            }
            if self.all_bf16 {
                let out_ptr = if write_out { self.scratch.d_xn_bf16.ptr() } else { 0 };
                let tpb: u32 = if e >= 2048 { 512 } else { 256 };
                let mut fbits = flags as u32;
                if h_is_bf16 {
                    fbits |= 4;
                }
                if !write_out {
                    fbits |= 8;
                }
                let mut ra = AsrOpArgs {
                    b0: h,
                    b1: sub_in,
                    b2: norm_w,
                    b3: out_ptr,
                    a0: m as u32,
                    a1: e as u32,
                    a2: fbits,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_res_add_rmsnorm_bf16",
                        &LaunchConfig::new([m as u32, 1, 1], [tpb, 1, 1], &self.stream),
                        &mut ra,
                    )?;
                }
                return Ok(NdInputs { bf16: out_ptr, q8: 0, ds: 0, fp8: 0, ue8: 0 });
            }
            if self.all_mxfp8 && (e & 63) == 0 {
                let (fp8, ue8) = if write_out {
                    (
                        self.scratch.d_x_fp8.as_ref().context("missing d_x_fp8")?.ptr(),
                        self.scratch.d_x_ue8.as_ref().context("missing d_x_ue8")?.ptr(),
                    )
                } else {
                    (0, 0)
                };
                let m_pad8 = if write_out { (m + 7) & !7 } else { m };
                let tpb: u32 = if e >= 2048 { 512 } else { 256 };
                let mut fbits = flags as u32;
                if h_is_bf16 {
                    fbits |= 4;
                }
                if !write_out {
                    fbits |= 8;
                }
                let mut ra = AsrOpArgs {
                    b0: h,
                    b1: sub_in,
                    b2: norm_w,
                    b3: fp8,
                    b4: ue8,
                    a0: m as u32,
                    a1: e as u32,
                    a2: fbits,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_res_add_rmsnorm_mxfp8",
                        &LaunchConfig::new([m_pad8 as u32, 1, 1], [tpb, 1, 1], &self.stream),
                        &mut ra,
                    )?;
                }
                return Ok(NdInputs { bf16: 0, q8: 0, ds: 0, fp8, ue8 });
            }
            let need_q8 = write_out && !self.all_scalar;
            let mut a = FlintElemArgs {
                h,
                sub_in,
                norm_w,
                out_bf16: if write_out { self.scratch.d_xn_bf16.ptr() } else { 0 },
                out_q8: if need_q8 { self.scratch.d_xn_q8.ptr() } else { 0 },
                out_ds: if need_q8 { self.scratch.d_xn_ds.ptr() } else { 0 },
                m: m as i32,
                dim: e as i32,
                flags,
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "fl_res_add_rmsnorm_q8",
                    &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream),
                    &mut a,
                )?;
            }
            Ok(NdInputs {
                bf16: self.scratch.d_xn_bf16.ptr(),
                q8: if need_q8 { self.scratch.d_xn_q8.ptr() } else { 0 },
                ds: if need_q8 { self.scratch.d_xn_ds.ptr() } else { 0 },
                fp8: 0,
                ue8: 0,
            })
        };

        let mut cur_bf16_h = bf16_h;
        let mut xn = res_norm(self.scratch.d_h.ptr(), 0, self.layers[0].attn_norm.ptr(), n_tok, 2, true, cur_bf16_h)?;

        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let sw_gx = ((ff / 32) as u32).div_ceil(8).min(64);
        let sw_gx_64 = ((ff / 64) as u32).div_ceil(8).min(64);
        let n_layers = self.layers.len();

        for (il, lyr) in self.layers.iter().enumerate() {
            let is_pruned = il + 1 == n_layers && prune_last;
            let eff_m = if is_pruned { n_readout } else { n_tok };

            // 1. K, V projections on all `n_tok` (BF16 outputs halve traffic)
            self.launch_lin(&lyr.w_k, xn, self.scratch.d_k_bf16.ptr(), n_tok, 0)?;
            self.launch_lin(&lyr.w_v, xn, self.scratch.d_v_bf16.ptr(), n_tok, 0)?;

            // 2. Q projection + YaRN RoPE -> [H, eff_m, 128] / [KV, n_tok, 128] F16
            if is_pruned {
                // K/V RoPE over all `n_tok` (`a4 = 1 | 2`: BF16 inputs, K/V-only)
                let mut rp_kv = AsrOpArgs {
                    b0: 0,
                    b1: self.scratch.d_k_bf16.ptr(),
                    b2: self.scratch.d_v_bf16.ptr(),
                    b3: 0,
                    b4: self.scratch.d_k_f16.ptr(),
                    b5: self.scratch.d_v_f16.ptr(),
                    b6: self.scratch.d_pos_and_inv.ptr(),
                    a0: n_tok as u32,
                    a1: (nh as u32) | ((nkv as u32) << 16),
                    a2: (hd as u32) | (((self.cfg.rope_dims / 2) as u32) << 16),
                    a3: self.cfg.rope_orig_ctx,
                    a4: 1 | 2,
                    a5: self.scratch.inv_freq_byte_off as u32,
                    f0: self.cfg.attn_temp_scale,
                    f1: self.yarn_attn_factor,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "nd_rope_qk_f16",
                        &LaunchConfig::new([n_tok as u32, (2 * nkv) as u32, 1], [64, 1, 1], &self.stream),
                        &mut rp_kv,
                    )?;
                }
                // Compact `d_h` to only the `n_readout` readout rows (promoting BF16 -> F32)
                let mut ga = AsrOpArgs {
                    b0: self.scratch.d_h.ptr(),
                    b1: self.scratch.d_prune_pos.ptr(),
                    b2: self.scratch.d_readout_out.ptr(),
                    a0: e as u32,
                    a1: u32::from(cur_bf16_h),
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_gather_f32_rows",
                        &LaunchConfig::new([((e / 4) as u32).div_ceil(256), n_readout as u32, 1], [256, 1, 1], &self.stream),
                        &mut ga,
                    )?;
                }
                copy_dtod_async(
                    self.scratch.d_h.ptr(),
                    self.scratch.d_readout_out.ptr(),
                    n_readout * e * 4,
                    &self.stream,
                )?;
                cur_bf16_h = false;
                let q_xn = res_norm(self.scratch.d_h.ptr(), 0, lyr.attn_norm.ptr(), n_readout, 2, true, false)?;
                self.launch_lin(&lyr.w_q, q_xn, self.scratch.d_q_bf16.ptr(), n_readout, 0)?;
                // Q-only RoPE over `n_readout` (`grid.y = nh`, `a4 = 1`: BF16 inputs)
                let mut rp_q = AsrOpArgs {
                    b0: self.scratch.d_q_bf16.ptr(),
                    b1: 0,
                    b2: 0,
                    b3: self.scratch.d_q_f16.ptr(),
                    b4: 0,
                    b5: 0,
                    b6: self.scratch.d_pos_last_and_inv.ptr(),
                    a0: n_readout as u32,
                    a1: (nh as u32) | ((nkv as u32) << 16),
                    a2: (hd as u32) | (((self.cfg.rope_dims / 2) as u32) << 16),
                    a3: self.cfg.rope_orig_ctx,
                    a4: 1,
                    a5: self.scratch.pos_last_inv_off as u32,
                    f0: self.cfg.attn_temp_scale,
                    f1: self.yarn_attn_factor,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "nd_rope_qk_f16",
                        &LaunchConfig::new([n_readout as u32, nh as u32, 1], [64, 1, 1], &self.stream),
                        &mut rp_q,
                    )?;
                }
            } else {
                self.launch_lin(&lyr.w_q, xn, self.scratch.d_q_bf16.ptr(), n_tok, 0)?;
                let mut rp = AsrOpArgs {
                    b0: self.scratch.d_q_bf16.ptr(),
                    b1: self.scratch.d_k_bf16.ptr(),
                    b2: self.scratch.d_v_bf16.ptr(),
                    b3: self.scratch.d_q_f16.ptr(),
                    b4: self.scratch.d_k_f16.ptr(),
                    b5: self.scratch.d_v_f16.ptr(),
                    b6: self.scratch.d_pos_and_inv.ptr(),
                    a0: n_tok as u32,
                    a1: (nh as u32) | ((nkv as u32) << 16),
                    a2: (hd as u32) | (((self.cfg.rope_dims / 2) as u32) << 16),
                    a3: self.cfg.rope_orig_ctx,
                    a4: 1, // BF16 Q/K/V inputs
                    a5: self.scratch.inv_freq_byte_off as u32,
                    f0: self.cfg.attn_temp_scale,
                    f1: self.yarn_attn_factor,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "nd_rope_qk_f16",
                        &LaunchConfig::new([n_tok as u32, (nh + 2 * nkv) as u32, 1], [64, 1, 1], &self.stream),
                        &mut rp,
                    )?;
                }
            }

            // 3. Bidirectional Multi-Segment Tensor-Core FlashAttention-2 -> direct BF16 when
            //    `w_o` uses W8A8, BF16, MXFP8, or scalar weights, else F32 -> `nd_f32_to_bf16_q8`.
            let o_needs_q8 = !self.all_mxfp8
                && !self.all_bf16
                && !self.all_w8a8
                && !lyr.w_o.as_qsc().is_some_and(|w| matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32));
            let fa_bf16 = !o_needs_q8;
            let (fa_segs_ptr, fa_n_segs, fa_q_tiles) = if is_pruned {
                (self.scratch.d_segs_last.ptr(), n_readout as u32, 1u32)
            } else {
                (self.scratch.d_segs.ptr(), n_segs as u32, max_q_tiles)
            };
            let mut fa = AsrOpArgs {
                b0: self.scratch.d_q_f16.ptr(),
                b1: self.scratch.d_k_f16.ptr(),
                b2: self.scratch.d_v_f16.ptr(),
                b3: if fa_bf16 { self.scratch.d_xn_bf16.ptr() } else { self.scratch.d_attn_f32.ptr() },
                b4: fa_segs_ptr,
                a0: n_tok as u32,
                a1: nh as u32,
                a2: nkv as u32,
                a3: fa_n_segs,
                a4: if is_pruned { n_readout as u32 } else { 0 },
                a5: u32::from(fa_bf16),
                f0: attn_scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "nd_seg_fa_hmma_d128",
                    &LaunchConfig::new([fa_q_tiles, nh as u32, fa_n_segs], [128, 1, 1], &self.stream),
                    &mut fa,
                )?;
            }

            // 4. Quantize attention output (if needed) + `w_o` projection -> BF16 `d_sub`
            let o_x = if self.all_w8a8 {
                self.quant_w8a8(
                    self.scratch.d_xn_bf16.ptr(),
                    self.scratch.d_xn_q8.ptr(),
                    self.scratch.d_xn_ds.ptr(),
                    eff_m,
                    qd,
                )?;
                NdInputs {
                    bf16: 0,
                    q8: self.scratch.d_xn_q8.ptr(),
                    ds: self.scratch.d_xn_ds.ptr(),
                    fp8: 0,
                    ue8: 0,
                }
            } else if o_needs_q8 {
                let mut q8 = AsrOpArgs {
                    b0: self.scratch.d_attn_f32.ptr(),
                    b1: self.scratch.d_xn_bf16.ptr(),
                    b2: self.scratch.d_xn_q8.ptr(),
                    b3: self.scratch.d_xn_ds.ptr(),
                    a0: qd as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "nd_f32_to_bf16_q8",
                        &LaunchConfig::new([eff_m as u32, 1, 1], [256, 1, 1], &self.stream),
                        &mut q8,
                    )?;
                }
                NdInputs {
                    bf16: self.scratch.d_xn_bf16.ptr(),
                    q8: self.scratch.d_xn_q8.ptr(),
                    ds: self.scratch.d_xn_ds.ptr(),
                    fp8: 0,
                    ue8: 0,
                }
            } else {
                let (fp8, ue8) = if self.all_mxfp8 {
                    self.quant_mxfp8(self.scratch.d_xn_bf16.ptr(), eff_m, qd)?
                } else {
                    (0, 0)
                };
                NdInputs { bf16: self.scratch.d_xn_bf16.ptr(), q8: 0, ds: 0, fp8, ue8 }
            };
            self.launch_lin(&lyr.w_o, o_x, self.scratch.d_sub.ptr(), eff_m, 0)?;

            // 5. Fused residual add (`h += bf16(sub)`) + ffn_norm -> `xn`
            xn = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), lyr.ffn_norm.ptr(), eff_m, 1, true, cur_bf16_h)?;

            // 6. SwiGLU MLP: BF16 gate+up -> fused `pplx_swiglu_bf16[_mxfp8]` -> BF16 `d_sub`
            let up_ptr = match &lyr.w_gate_up {
                NdGateUp::Fused(w) => {
                    self.launch_lin(w, xn, self.scratch.d_gate_up.ptr(), eff_m, 0)?;
                    0u64
                }
                NdGateUp::Split(wg, wu) => {
                    let up = self.scratch.d_gate_up.ptr() + (eff_m * ff * 2) as u64;
                    self.launch_lin(wg, xn, self.scratch.d_gate_up.ptr(), eff_m, 0)?;
                    self.launch_lin(wu, xn, up, eff_m, 0)?;
                    up
                }
            };
            let sw_x = if self.all_w8a8 {
                let mut swa = AsrOpArgs {
                    b0: self.scratch.d_gate_up.ptr(),
                    b1: up_ptr,
                    b2: self.scratch.d_sw_q8.ptr(),
                    b3: self.scratch.d_sw_ds.ptr(),
                    a0: eff_m as u32,
                    a1: ff as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_swiglu_bf16_w8a8",
                        &LaunchConfig::new([eff_m as u32, 1, 1], [512, 1, 1], &self.stream),
                        &mut swa,
                    )?;
                }
                NdInputs {
                    bf16: 0,
                    q8: self.scratch.d_sw_q8.ptr(),
                    ds: self.scratch.d_sw_ds.ptr(),
                    fp8: 0,
                    ue8: 0,
                }
            } else if self.all_mxfp8 && (ff & 63) == 0 {
                let fp8 = self.scratch.d_x_fp8.as_ref().context("missing d_x_fp8")?.ptr();
                let ue8 = self.scratch.d_x_ue8.as_ref().context("missing d_x_ue8")?.ptr();
                let m_pad8 = (eff_m + 7) & !7;
                let mut swa = AsrOpArgs {
                    b0: self.scratch.d_gate_up.ptr(),
                    b1: up_ptr,
                    b2: fp8,
                    b3: ue8,
                    a0: eff_m as u32,
                    a1: ff as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_swiglu_bf16_mxfp8",
                        &LaunchConfig::new([sw_gx_64, m_pad8 as u32, 1], [256, 1, 1], &self.stream),
                        &mut swa,
                    )?;
                }
                NdInputs { bf16: 0, q8: 0, ds: 0, fp8, ue8 }
            } else {
                let down_needs_q8 = !self.all_bf16
                    && !lyr
                        .w_down
                        .as_qsc()
                        .is_some_and(|w| matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32));
                let mut swa = AsrOpArgs {
                    b0: self.scratch.d_gate_up.ptr(),
                    b1: up_ptr,
                    b2: self.scratch.d_sw_bf16.ptr(),
                    b3: if down_needs_q8 { self.scratch.d_sw_q8.ptr() } else { 0 },
                    b4: if down_needs_q8 { self.scratch.d_sw_ds.ptr() } else { 0 },
                    a0: eff_m as u32,
                    a1: ff as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_swiglu_bf16",
                        &LaunchConfig::new([sw_gx, eff_m as u32, 1], [256, 1, 1], &self.stream),
                        &mut swa,
                    )?;
                }
                NdInputs {
                    bf16: self.scratch.d_sw_bf16.ptr(),
                    q8: if down_needs_q8 { self.scratch.d_sw_q8.ptr() } else { 0 },
                    ds: if down_needs_q8 { self.scratch.d_sw_ds.ptr() } else { 0 },
                    fp8: 0,
                    ue8: 0,
                }
            };
            self.launch_lin(&lyr.w_down, sw_x, self.scratch.d_sub.ptr(), eff_m, 0)?;

            // 7. Fused residual add (`h += bf16(sub)`) + next layer's attn_norm (or add-only on final layer)
            if il + 1 < n_layers {
                xn = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), self.layers[il + 1].attn_norm.ptr(), eff_m, 1, true, cur_bf16_h)?;
            } else {
                let _ = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), self.out_norm.ptr(), eff_m, 1, false, cur_bf16_h)?;
            }
        }

        // 8. Gather readout positions + final RMSNorm -> [n_readout, e] F32
        let mut gnm = AsrOpArgs {
            b0: self.scratch.d_h.ptr(),
            b1: self.out_norm.ptr(),
            b2: self.scratch.d_readout_pos.ptr(),
            b3: self.scratch.d_readout_out.ptr(),
            a0: e as u32,
            f0: eps,
            ..Default::default()
        };
        let gather_kern = if cur_bf16_h { "pplx_gather_rmsnorm_bf16_f32" } else { "nd_gather_rmsnorm_f32" };
        unsafe {
            self.kernels.launch(
                gather_kern,
                &LaunchConfig::new([n_readout as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut gnm,
            )?;
        }
        self.stream.synchronize()?;

        let mut hidden = vec![0.0f32; n_readout * e];
        self.scratch.d_readout_out.read(0, bytemuck::cast_slice_mut(&mut hidden))?;
        Ok(hidden)
    }

    pub fn eval_readout_candidate_logits(
        &mut self,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let hidden = self.eval_readout_hidden(input_ids, position_ids, segments, readout_positions)?;
        let e = self.cfg.n_embd as usize;
        let n_cand = self.label_token_ids.len();
        let mut out = Vec::with_capacity(readout_positions.len());
        for qi in 0..readout_positions.len() {
            let h = &hidden[qi * e..(qi + 1) * e];
            let mut row = Vec::with_capacity(n_cand);
            for ci in 0..n_cand {
                let w = &self.label_weights_f32[ci * e..(ci + 1) * e];
                let mut acc = 0.0f64;
                for i in 0..e {
                    acc += (h[i] as f64) * (w[i] as f64);
                }
                row.push(acc as f32);
            }
            out.push(row);
        }
        Ok(out)
    }
}
