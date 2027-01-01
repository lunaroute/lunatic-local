//! Native zero-`cuBLAS` CUDA forward-pass engine for Perplexity `pplx-decider-v4`
//! (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B) on NVIDIA DGX Spark (`GB10`, `sm_121a`).
//!
//! - `.qsc` projections through `QscLinear` (all formats; wave-aware `launch_prequant_ex`, plus
//!   Blackwell `QMMA.SF.16832` `MXFP8` on `Q8_0` weights with shared pre-quantized activations and
//!   L2 CTA swizzle; fused `[2 * n_ff, e]` `gate+up`; BF16 `d_sub` / `d_gate_up` intermediates)
//! - GDN layers through the standalone Qwen3.5 GDN kernels (`q4_gdn_conv_silu*`, `q4_gdn_qk_norm_gb`,
//!   `q4_gdn_chunk16_tc`, `q4_gdn_norm_gate_q8`): `Separate` mode runs every unit as a read-only
//!   segment from the permanently zeroed state; `Isolated` mode primes state slot 0 per layer
//! - Non-causal output-gated full attention through `pplx_seg_fa_hmma_d256` fed by
//!   `pplx_{q,kv}_norm_mrope_*`, with full final-layer readout pruning (`prune_last`: K/V over `n`,
//!   Q/attention/O/MLP over only the `n_ro` readout rows)
//! - Readout dot product on the host; zero persistent KV cache

use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use model::nemotron_decision::DecisionSegment;
use model::pplx_decider::{PackedPplxBatch, PplxDeciderConfig};
use model::qwen35::Qwen35Ffn;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::time::Instant;

use crate::params::{AsrOpArgs, FlintElemArgs, Q4GdnArgs, QscLinearArgs, QscQuantXArgs, QscSplitKReduceArgs};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{copy_dtod_async, Context, Device, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Sm, Stream};

/// Dynamic shared memory of `pplx_seg_fa_hmma_d256`: `(BQ + 4 * BK) * 264 * 2` bytes.
pub const FA_SMEM: u32 = (64 + 4 * 32) * 264 * 2;
/// `d_state` flag (`0x10000`): the GDN kernels read a split operand (`ba` or `z`).
const GDN_FLAG_SPLIT: i32 = 0x10000;
/// Minimum token batch `m` at which Blackwell `Q8_0` weights switch from `IMMA32` to `MXFP8`
/// (`QMMA.SF.16832` 128x128 tiles). Overridable via `LUNATIC_PPLX_MXFP8_MIN_M`.
const DEFAULT_MXFP8_MIN_M: usize = 65;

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

fn upload_qsc(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str) -> Result<QscLinear> {
    let sc_f32 = model::flint::read_weight_scale_scalar(g, name)?;
    let opt = if (sc_f32 - 1.0).abs() > 1e-7 { Some(sc_f32) } else { None };
    QscLinear::upload_full(ctx, sc, name, opt, true)
}

/// Dequantize a 2D GGUF tensor into contiguous BF16 bytes in parallel (for GPU `token_embd` lookup).
fn dequant_gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = g.tensor_bytes(name)?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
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
                    for j in 0..cols {
                        dst[j] = half::bf16::from_f32(f32_row[j]).to_bits();
                    }
                }
            });
        }
    });
    Ok(bytemuck::cast_slice(&out).to_vec())
}

/// `ssm_beta` + `ssm_alpha`: merged `[2 * nv, e]` or two `[nv, e]` projections.
enum Ba {
    Fused(QscLinear),
    Split(QscLinear, QscLinear),
}

/// `ffn_gate` + `ffn_up`: merged `[2 * n_ff, e]` (when formats/scales match) or two `[n_ff, e]`.
enum FfnGateUp {
    Fused(QscLinear),
    Split(QscLinear, QscLinear),
}

enum Mixer {
    Gdn {
        gdn_idx: usize,
        w_qkv: QscLinear,
        w_gate: Option<QscLinear>,
        ba: Ba,
        conv_w: DeviceBuffer,
        ssm_dt: DeviceBuffer,
        ssm_a: DeviceBuffer,
        ssm_norm: DeviceBuffer,
        w_out: QscLinear,
    },
    Attn {
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
        q_norm: DeviceBuffer,
        k_norm: DeviceBuffer,
        w_out: QscLinear,
    },
}

struct Layer {
    attn_norm: DeviceBuffer,
    post_norm: DeviceBuffer,
    mixer: Mixer,
    w_gate_up: FfnGateUp,
    w_down: QscLinear,
}

impl Layer {
    fn for_each_linear_mut(&mut self, mut f: impl FnMut(&mut QscLinear) -> Result<()>) -> Result<()> {
        match &mut self.mixer {
            Mixer::Gdn { w_qkv, w_gate, ba, w_out, .. } => {
                f(w_qkv)?;
                if let Some(wg) = w_gate {
                    f(wg)?;
                }
                match ba {
                    Ba::Fused(w) => f(w)?,
                    Ba::Split(wb, wa) => {
                        f(wb)?;
                        f(wa)?;
                    }
                }
                f(w_out)?;
            }
            Mixer::Attn { w_q, w_k, w_v, w_out, .. } => {
                f(w_q)?;
                f(w_k)?;
                f(w_v)?;
                f(w_out)?;
            }
        }
        match &mut self.w_gate_up {
            FfnGateUp::Fused(w) => f(w)?,
            FfnGateUp::Split(wg, wu) => {
                f(wg)?;
                f(wu)?;
            }
        }
        f(&mut self.w_down)
    }

    fn all_linears(&self, mut p: impl FnMut(&QscLinear) -> bool) -> bool {
        let mix_ok = match &self.mixer {
            Mixer::Gdn { w_qkv, w_gate, ba, w_out, .. } => {
                p(w_qkv)
                    && w_gate.as_ref().map_or(true, &mut p)
                    && match ba {
                        Ba::Fused(w) => p(w),
                        Ba::Split(wb, wa) => p(wb) && p(wa),
                    }
                    && p(w_out)
            }
            Mixer::Attn { w_q, w_k, w_v, w_out, .. } => p(w_q) && p(w_k) && p(w_v) && p(w_out),
        };
        let gu_ok = match &self.w_gate_up {
            FfnGateUp::Fused(w) => p(w),
            FfnGateUp::Split(wg, wu) => p(wg) && p(wu),
        };
        mix_ok && gu_ok && p(&self.w_down)
    }
}

#[derive(Clone, Copy)]
struct Inputs {
    bf16: u64,
    q8: u64,
    ds: u64,
    fp8: u64,
    ue8: u64,
}

struct Scratch {
    cap_tok: usize,
    cap_segs: usize,
    cap_ro: usize,
    d_h: DeviceBuffer,
    d_sub: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_x_fp8: Option<DeviceBuffer>,
    d_x_ue8: Option<DeviceBuffer>,
    d_tokens: DeviceBuffer,
    d_attn_f32: DeviceBuffer,
    d_q_bf16: DeviceBuffer,
    d_k_bf16: DeviceBuffer,
    d_v_bf16: DeviceBuffer,
    d_q_f16: DeviceBuffer,
    d_gate_f16: DeviceBuffer,
    d_k_f16: DeviceBuffer,
    d_v_f16: DeviceBuffer,
    d_gate_up: DeviceBuffer,
    d_sw_bf16: DeviceBuffer,
    d_sw_q8: DeviceBuffer,
    d_sw_ds: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_z: DeviceBuffer,
    d_qkv_silu: DeviceBuffer,
    d_ba: DeviceBuffer,
    d_gb: DeviceBuffer,
    d_delta_out: DeviceBuffer,
    d_gdn_bf16: DeviceBuffer,
    d_gdn_q8: DeviceBuffer,
    d_gdn_ds: DeviceBuffer,
    d_mrope: DeviceBuffer,
    d_mrope_last: DeviceBuffer,
    d_segs: DeviceBuffer,
    d_segs_last: DeviceBuffer,
    d_frame: DeviceBuffer,
    d_prune_pos: DeviceBuffer,
    d_readout_pos: DeviceBuffer,
    d_readout_out: DeviceBuffer,
    d_splitk: DeviceBuffer,
}

pub struct PplxDeciderCuda {
    pub cfg: PplxDeciderConfig,
    pub max_ctx: usize,
    device_name: String,
    gguf: Gguf,
    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    embed_w: Option<MemBuffer>,
    layers: Vec<Layer>,
    n_gdn: usize,
    all_scalar: bool,
    has_mxfp8: bool,
    all_mxfp8: bool,
    mxfp8_min_m: usize,
    out_norm: DeviceBuffer,
    /// State slot 0 for every GDN layer: zeroed once at load; untouched by `Separate` mode,
    /// re-zeroed per layer by `Isolated` mode before scanning `0..ctx_len`.
    conv_state: DeviceBuffer,
    ssm_state: DeviceBuffer,
    state_dirty: bool,
    scratch: Scratch,
    /// Debug tap: when set, `eval_readouts` copies layer 0's GDN intermediates here.
    pub debug_tap: bool,
    pub debug_out: Vec<Vec<f32>>,
}

fn n_ff_of(cfg: &PplxDeciderConfig) -> Result<usize> {
    match cfg.qwen35.ffn {
        Qwen35Ffn::Dense { n_ff } => Ok(n_ff as usize),
        _ => anyhow::bail!("pplx-decider-v4 requires dense FFN"),
    }
}

fn resolve_device(ordinal: Option<usize>) -> Result<Device> {
    let idx = ordinal.unwrap_or(0);
    Device::get(idx).with_context(|| format!("CUDA device {idx}"))
}

fn gdn_seg_frame(n_tok: usize, ranges: &[(usize, usize)]) -> Vec<u32> {
    let stab = 4 + n_tok;
    let mut f = vec![0u32; stab + 2 * ranges.len()];
    f[2] = stab as u32;
    f[3] = 16;
    for (s, (off, len)) in ranges.iter().enumerate() {
        f[stab + 2 * s] = *off as u32;
        f[stab + 2 * s + 1] = *len as u32;
    }
    f
}

const GDN_FRAME_CTX: [u32; 8] = [0, 0, 1, 0, 0, 0, 0, 0];

impl PplxDeciderCuda {
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        cfg: &PplxDeciderConfig,
        sc: &Sidecar,
        max_ctx: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let device_name = dev.name()?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        kernels
            .function("pplx_seg_fa_hmma_d256")?
            .set_max_dyn_smem(FA_SMEM)?;
        let q = &cfg.qwen35;
        ensure!(q.d_state == 128, "pplx-decider-v4 CUDA expects d_state == 128, got {}", q.d_state);
        ensure!(q.head_dim == 256, "pplx-decider-v4 CUDA expects head_dim == 256, got {}", q.head_dim);
        ensure!(q.conv_kernel == 4, "pplx-decider-v4 CUDA expects conv_kernel == 4, got {}", q.conv_kernel);
        let e = q.n_embd as usize;
        let n_ff = n_ff_of(cfg)?;
        ensure!(e % 32 == 0 && n_ff % 32 == 0, "n_embd and n_ff must be multiples of 32");
        let conv_dim = q.conv_dim() as usize;

        let out_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let mut layers = Vec::with_capacity(q.n_layer() as usize);
        let mut n_gdn = 0usize;
        for il in 0..q.n_layer() as usize {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let post_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let mixer = if q.is_recr[il] {
                let gdn_idx = n_gdn;
                n_gdn += 1;
                let (w_qkv, w_gate) = if sc.tensor(&pfx("attn_qkv_gate.weight")).is_some() {
                    (upload_qsc(&ctx, g, sc, &pfx("attn_qkv_gate.weight"))?, None)
                } else {
                    (
                        upload_qsc(&ctx, g, sc, &pfx("attn_qkv.weight"))?,
                        Some(upload_qsc(&ctx, g, sc, &pfx("attn_gate.weight"))?),
                    )
                };
                let ba = if sc.tensor(&pfx("ssm_beta_alpha.weight")).is_some() {
                    Ba::Fused(upload_qsc(&ctx, g, sc, &pfx("ssm_beta_alpha.weight"))?)
                } else {
                    let beta_name = pfx("ssm_beta.weight");
                    let alpha_name = pfx("ssm_alpha.weight");
                    let beta_sc = model::flint::read_weight_scale_scalar(g, &beta_name)?;
                    let alpha_sc = model::flint::read_weight_scale_scalar(g, &alpha_name)?;
                    let nv = q.dt_rank as usize;
                    let merged = if (beta_sc - alpha_sc).abs() <= 1e-7 {
                        QscLinear::upload_merged_row_ranges(
                            &ctx,
                            sc,
                            &[(&beta_name, &[(0, nv)]), (&alpha_name, &[(0, nv)])],
                            e,
                            if (beta_sc - 1.0).abs() > 1e-7 { Some(beta_sc) } else { None },
                            true,
                        )?
                    } else {
                        None
                    };
                    match merged {
                        Some(w) => Ba::Fused(w),
                        None => Ba::Split(upload_qsc(&ctx, g, sc, &beta_name)?, upload_qsc(&ctx, g, sc, &alpha_name)?),
                    }
                };
                Mixer::Gdn {
                    gdn_idx,
                    w_qkv,
                    w_gate,
                    ba,
                    conv_w: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?,
                    ssm_dt: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?)?,
                    ssm_a: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("ssm_a"))?)?,
                    ssm_norm: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?,
                    w_out: upload_qsc(&ctx, g, sc, &pfx("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    w_q: upload_qsc(&ctx, g, sc, &pfx("attn_q.weight"))?,
                    w_k: upload_qsc(&ctx, g, sc, &pfx("attn_k.weight"))?,
                    w_v: upload_qsc(&ctx, g, sc, &pfx("attn_v.weight"))?,
                    q_norm: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?)?,
                    k_norm: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?)?,
                    w_out: upload_qsc(&ctx, g, sc, &pfx("attn_output.weight"))?,
                }
            };
            let gate_name = pfx("ffn_gate.weight");
            let up_name = pfx("ffn_up.weight");
            let gate_sc = model::flint::read_weight_scale_scalar(g, &gate_name)?;
            let up_sc = model::flint::read_weight_scale_scalar(g, &up_name)?;
            let w_gate_up = if (gate_sc - up_sc).abs() <= 1e-7 {
                match QscLinear::upload_merged_row_ranges(
                    &ctx,
                    sc,
                    &[(&gate_name, &[(0, n_ff)]), (&up_name, &[(0, n_ff)])],
                    e,
                    if (gate_sc - 1.0).abs() > 1e-7 { Some(gate_sc) } else { None },
                    true,
                )? {
                    Some(w) => FfnGateUp::Fused(w),
                    None => FfnGateUp::Split(upload_qsc(&ctx, g, sc, &gate_name)?, upload_qsc(&ctx, g, sc, &up_name)?),
                }
            } else {
                FfnGateUp::Split(upload_qsc(&ctx, g, sc, &gate_name)?, upload_qsc(&ctx, g, sc, &up_name)?)
            };
            layers.push(Layer {
                attn_norm,
                post_norm,
                mixer,
                w_gate_up,
                w_down: upload_qsc(&ctx, g, sc, &pfx("ffn_down.weight"))?,
            });
        }

        // Pre-repack `Q8_0` projections to Blackwell `MXFP8` (`QMMA.SF.16832`) when `Q8_0` is the
        // primary quantization (never on a `Q4_1` checkpoint where only tiny `w_ba` is `Q8_0`) and
        // VRAM headroom permits.
        let mut q8_shadow_bytes = 0usize;
        let mut n_q8_lin = 0usize;
        let mut n_tot_lin = 0usize;
        for lyr in &mut layers {
            lyr.for_each_linear_mut(|w| {
                n_tot_lin += 1;
                if w.canonical == Canonical::Q8 && (w.rows & 15) == 0 && (w.cols & 63) == 0 {
                    n_q8_lin += 1;
                    q8_shadow_bytes += w.rows * w.cols + (w.rows / 16) * (w.cols / 64) * 64;
                }
                Ok(())
            })?;
        }
        let free_mem = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let want_mxfp8 = sm.has_nvfp4_hw()
            && q8_shadow_bytes > 0
            && n_q8_lin * 2 >= n_tot_lin
            && !crate::runner::env_flag("LUNATIC_NO_PPLX_MXFP8")
            && free_mem > q8_shadow_bytes + (4usize << 30);
        let mut n_mxfp8 = 0usize;
        if want_mxfp8 {
            for lyr in &mut layers {
                lyr.for_each_linear_mut(|w| {
                    if w.enable_mxfp8_q8_sm120(&ctx, &kernels, &stream)? {
                        n_mxfp8 += 1;
                    }
                    Ok(())
                })?;
            }
        }
        let has_mxfp8 = n_mxfp8 > 0;
        let all_mxfp8 = has_mxfp8 && layers.iter().all(|l| l.all_linears(|w| w.mxfp8_q8_sm120.is_some()));
        let all_scalar = layers.iter().all(|l| {
            l.all_linears(|w| matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32))
        });
        let mxfp8_min_m = std::env::var("LUNATIC_PPLX_MXFP8_MIN_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MXFP8_MIN_M);

        let nv = q.dt_rank as usize;
        let conv_state = DeviceBuffer::alloc(&ctx, n_gdn * conv_dim * 3 * 4)?;
        let ssm_state = DeviceBuffer::alloc(&ctx, n_gdn * nv * 128 * 128 * 4)?;
        conv_state.zero()?;
        ssm_state.zero()?;
        // Upload BF16 `token_embd` once for zero-copy GPU lookup on text-only decision batches.
        let embed_w = if !crate::runner::env_flag("LUNATIC_NO_GPU_EMBED") {
            dequant_gguf_2d_bf16(g, "token_embd.weight")
                .and_then(|b| MemBuffer::upload_host_mapped_or_device(&ctx, &b))
                .ok()
        } else {
            None
        };
        let scratch = alloc_scratch(&ctx, e, n_ff, q, 1024, 64, 64, has_mxfp8)?;

        eprintln!(
            "PplxDeciderCuda loaded ({device_name} {}): {}L pplx-decider-v4 (E={}, {}H/{}KV x {}D, {} GDN, {} codes{}) in {:.0} ms",
            sm.arch_name(),
            q.n_layer(),
            e,
            q.head_count,
            q.head_count_kv,
            q.head_dim,
            n_gdn,
            cfg.codes.len(),
            if all_mxfp8 {
                format!(", MXFP8 m>={mxfp8_min_m}")
            } else if has_mxfp8 {
                format!(", partial MXFP8 ({n_mxfp8}) m>={mxfp8_min_m}")
            } else {
                String::new()
            },
            t0.elapsed().as_secs_f64() * 1e3
        );
        let gguf = Gguf::open(&g.path)?;
        Ok(Self {
            cfg: cfg.clone(),
            max_ctx,
            device_name,
            gguf,
            ctx,
            stream,
            kernels,
            embed_w,
            layers,
            n_gdn,
            all_scalar,
            has_mxfp8,
            all_mxfp8,
            mxfp8_min_m,
            out_norm,
            conv_state,
            ssm_state,
            state_dirty: false,
            scratch,
            debug_tap: false,
            debug_out: Vec::new(),
        })
    }

    pub fn open_default(
        g: &Gguf,
        cfg: &PplxDeciderConfig,
        sc: &Sidecar,
        max_ctx: usize,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        Self::open_on_device(resolve_device(device_ordinal)?, g, cfg, sc, max_ctx)
    }

    pub fn backend_summary(&self) -> String {
        if self.all_mxfp8 {
            format!("cuda TP=1 ({}), pplx-decider-v4 (MXFP8)", self.device_name)
        } else {
            format!("cuda TP=1 ({}), pplx-decider-v4", self.device_name)
        }
    }

    /// True when the BF16 embedding table is loaded on the GPU for `eval_readouts_ids`.
    pub fn has_gpu_embed(&self) -> bool {
        self.embed_w.is_some()
    }

    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.qwen35.n_embd as usize;
        let name = "token_embd.weight";
        let t = self.gguf.tensors.iter().find(|t| t.name == name).context("missing token_embd.weight")?;
        let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
        let row_bytes = (e / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let vocab = t.dims.get(1).copied().unwrap_or(1) as usize;
        let raw = self.gguf.tensor_bytes(name)?;
        let mut out = vec![0.0f32; ids.len() * e];
        for (i, &id) in ids.iter().enumerate() {
            let tid = id as usize;
            ensure!(tid < vocab, "token id {tid} out of range (vocab={vocab})");
            let off = tid * row_bytes;
            dequant_row(canon, &raw[off..off + row_bytes], &mut out[i * e..(i + 1) * e]);
        }
        Ok(out)
    }

    /// Quantize `[m, cols]` BF16 activations once into the shared `(d_x_fp8, d_x_ue8)` MXFP8 buffers.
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

    /// Launch one dense projection: Blackwell `MXFP8` (`QMMA.SF.16832`) when active and pre-repacked,
    /// otherwise wave-aware `QscLinear::launch_prequant_ex`.
    fn launch_lin(&self, w: &QscLinear, x: Inputs, out: u64, m: usize, mode: i32) -> Result<()> {
        let sk_buf = Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()));
        if x.fp8 != 0 && m >= self.mxfp8_min_m {
            if let Some((w_fp8, ws_ue8)) = &w.mxfp8_q8_sm120 {
                let gn = (w.rows as u32).div_ceil(128);
                let gm = (m as u32).div_ceil(128);
                let tiles = gn.saturating_mul(gm);
                let max_sk = ((w.cols / 64) / 4).clamp(1, 8) as u32;
                let wave = self.kernels.sm_count.saturating_mul(2);
                let want_sk = if tiles < wave {
                    (wave / tiles.max(1)).clamp(1, max_sk)
                } else {
                    1u32
                };
                let plane = m.saturating_mul(w.rows).saturating_mul(4);
                let (sk, gemm_out) = if want_sk > 1 && plane > 0 && self.scratch.d_splitk.len() >= plane * want_sk as usize {
                    (want_sk, self.scratch.d_splitk.ptr())
                } else {
                    (1u32, out)
                };
                let l2_swizzle = if crate::runner::env_flag("LUNATIC_NO_L2_SWIZZLE") { 0 } else { 0x10000 };
                let mut ga = QscLinearArgs {
                    codes: w_fp8.ptr(),
                    params: ws_ue8.ptr(),
                    x: x.fp8,
                    x_q8_ds: x.ue8,
                    tensor_sc: w.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out: gemm_out,
                    m: m as i32,
                    n: w.rows as i32,
                    k: w.cols as i32,
                    fmt: w.fmt,
                    mode: (if sk > 1 { 1 } else { mode }) | ((sk as i32) << 8) | l2_swizzle,
                    softcap: 0.0,
                    unpadded_n: 0,
                    x_is_q8: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                        &LaunchConfig::new([gm, gn, sk], [256, 1, 1], &self.stream),
                        &mut ga,
                    )?;
                }
                if sk > 1 {
                    let total = (m * w.rows) as i32;
                    let mut ra = QscSplitKReduceArgs {
                        partials: gemm_out,
                        out,
                        total_elems: total,
                        split_k: sk as i32,
                        mode,
                        unpadded_n: 0,
                        n: w.rows as i32,
                        softcap: 0.0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "qsc_splitk_reduce_f32",
                            &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                            &mut ra,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        // Wave-aware Split-K for BF16-output (`mode == 0`) small-M grids on `Q4_1`/`Q8`/etc. and
        // `BF16` weights (`launch_prequant_ex`'s `compute_prefill_split_k` is gated to `mode == 1`).
        let is_scalar = matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
        if mode == 0 && m >= 17 && self.scratch.d_splitk.len() > 0 {
            let gn128 = (w.rows as u32).div_ceil(128);
            let gm128 = (m as u32).div_ceil(128);
            let wave = self.kernels.sm_count.saturating_mul(2);
            if !is_scalar && x.q8 != 0 {
                let use_bm64 = m <= 64
                    || (m <= 256 && self.kernels.sm_count <= 48 && gn128.saturating_mul(gm128) < self.kernels.sm_count);
                let bm = if use_bm64 { 64u32 } else { 128u32 };
                let ctas = gn128.saturating_mul((m as u32).div_ceil(bm));
                if ctas < wave {
                    let want_sk = wave.div_ceil(ctas.max(1)).clamp(2, 8) as usize;
                    if w.try_launch_prefill_splitk(
                        &self.kernels,
                        &self.stream,
                        x.q8,
                        x.ds,
                        out,
                        m,
                        mode,
                        self.scratch.d_splitk.ptr(),
                        self.scratch.d_splitk.len(),
                        want_sk,
                    )? {
                        return Ok(());
                    }
                }
            } else if is_scalar && x.bf16 != 0 && (w.cols & 63) == 0 && self.kernels.sm.has_imma_s8() {
                let tiles = gn128.saturating_mul(gm128);
                let max_sk = ((w.cols / 64) / 4).clamp(1, 4) as u32;
                let plane = m.saturating_mul(w.rows).saturating_mul(4);
                if tiles < wave && max_sk > 1 && plane > 0 {
                    let want_sk = wave.div_ceil(tiles.max(1)).clamp(2, max_sk);
                    let fit = (self.scratch.d_splitk.len() / plane).min(want_sk as usize) as u32;
                    if fit > 1 {
                        let kname = match w.canonical {
                            Canonical::Bf16 => "qsc_gemm_hmma_bf16_bf16_128x128",
                            Canonical::F16 => "qsc_gemm_hmma_bf16_f16_128x128",
                            _ => "qsc_gemm_hmma_bf16_f32_128x128",
                        };
                        let mut la = QscLinearArgs {
                            codes: w.codes.ptr(),
                            params: w.params.as_ref().map_or(0, DeviceBuffer::ptr),
                            x: x.bf16,
                            x_q8_ds: 0,
                            tensor_sc: w.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            out: self.scratch.d_splitk.ptr(),
                            m: m as i32,
                            n: w.rows as i32,
                            k: w.cols as i32,
                            fmt: w.fmt,
                            mode: 1 | ((fit as i32) << 8),
                            softcap: 0.0,
                            unpadded_n: 0,
                            x_is_q8: 0,
                        };
                        unsafe {
                            self.kernels.launch(
                                kname,
                                &LaunchConfig::new([gm128, gn128, fit], [256, 1, 1], &self.stream),
                                &mut la,
                            )?;
                            let total = (m * w.rows) as i32;
                            let mut ra = QscSplitKReduceArgs {
                                partials: self.scratch.d_splitk.ptr(),
                                out,
                                total_elems: total,
                                split_k: fit as i32,
                                mode,
                                unpadded_n: 0,
                                n: w.rows as i32,
                                softcap: 0.0,
                            };
                            self.kernels.launch(
                                "qsc_splitk_reduce_f32",
                                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                                &mut ra,
                            )?;
                        }
                        return Ok(());
                    }
                }
            }
        }
        w.launch_prequant_ex(
            &self.kernels,
            &self.stream,
            x.bf16,
            x.q8,
            x.ds,
            out,
            m,
            mode,
            0.0,
            0,
            sk_buf,
        )
    }

    pub fn eval_readouts(
        &mut self,
        packed_embeds: &[f32],
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.eval_readouts_impl(EvalInput::Embeds(packed_embeds), batch, readout_weights_f32)
    }

    /// Text-only fast path: looks up `packed_ids` directly on GPU from the BF16 `token_embd`
    /// table (zero CPU embedding dequantization and zero `O(N * E)` host-to-device copy).
    pub fn eval_readouts_ids(
        &mut self,
        packed_ids: &[u32],
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.eval_readouts_impl(EvalInput::Ids(packed_ids), batch, readout_weights_f32)
    }

    fn eval_readouts_impl(
        &mut self,
        input: EvalInput<'_>,
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let n = batch.n_tokens();
        let n_attn_segs = batch.attn_segments.len();
        let n_ro = batch.readout_positions.len();
        ensure!(n > 0 && n_attn_segs > 0 && n_ro > 0, "empty pplx-decider batch");
        let e = self.cfg.qwen35.n_embd as usize;
        match input {
            EvalInput::Embeds(emb) => {
                ensure!(emb.len() == n * e, "packed_embeds len {} != {n} * {e}", emb.len());
            }
            EvalInput::Ids(ids) => {
                ensure!(ids.len() == n, "packed_ids len {} != {n}", ids.len());
            }
        }
        let n_gdn_segs = batch.gdn_seg_starts.len();
        self.ctx.bind()?;
        self.ensure_scratch(n, n_attn_segs.max(n_gdn_segs).max(n_ro), n_ro)?;

        let q = &self.cfg.qwen35;
        let n_ff = n_ff_of(&self.cfg)?;
        let eps = q.rms_eps;
        let nh = q.head_count as usize;
        let nkv = q.head_count_kv as usize;
        let hd = q.head_dim as usize;
        let nv = q.dt_rank as usize;
        let nk = q.n_group as usize;
        let cd = q.conv_dim() as usize;
        let qd = nh * hd;
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        let last_is_attn = matches!(self.layers.last().map(|l| &l.mixer), Some(Mixer::Attn { .. }));
        let prune_last = last_is_attn && n_ro < n && !crate::runner::env_flag("LUNATIC_NO_PPLX_PRUNE_LAST");
        // Keep the intra-forward residual stream `d_h` in BF16 on the Blackwell `all_mxfp8` path
        // (cuts `pplx_res_add_rmsnorm_mxfp8` LPDDR5x traffic by 36%; `LUNATIC_NO_BF16_H=1` opts out).
        let bf16_h = self.all_mxfp8
            && n >= self.mxfp8_min_m
            && (e & 63) == 0
            && !crate::runner::env_flag("LUNATIC_NO_BF16_H");

        let use_mxfp8_for = |m: usize| self.has_mxfp8 && m >= self.mxfp8_min_m;
        let need_q8_for = |m: usize| !(self.all_scalar || (self.all_mxfp8 && m >= self.mxfp8_min_m));

        // Populate `d_h` via GPU `token_embd` lookup (text-only) or uploaded embeddings (multimodal).
        match input {
            EvalInput::Ids(ids) => {
                if let Some(ref ew) = self.embed_w {
                    self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(ids), &self.stream)?;
                    let mut ea = AsrOpArgs {
                        b0: self.scratch.d_tokens.ptr(),
                        b1: ew.ptr(),
                        b2: self.scratch.d_h.ptr(),
                        a0: e as u32,
                        a1: u32::from(bf16_h),
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "pplx_embed_lookup",
                            &LaunchConfig::new([n as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut ea,
                        )?;
                    }
                } else {
                    let emb = self.embed_tokens(ids)?;
                    if bf16_h {
                        let bf: Vec<u16> = emb.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
                        self.scratch.d_h.write_async(0, bytemuck::cast_slice(&bf), &self.stream)?;
                    } else {
                        self.scratch.d_h.write_async(0, bytemuck::cast_slice(&emb), &self.stream)?;
                    }
                }
            }
            EvalInput::Embeds(emb) => {
                if bf16_h {
                    let bf: Vec<u16> = emb.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
                    self.scratch.d_h.write_async(0, bytemuck::cast_slice(&bf), &self.stream)?;
                } else {
                    self.scratch.d_h.write_async(0, bytemuck::cast_slice(emb), &self.stream)?;
                }
            }
        }
        let mrope: Vec<u32> = batch.mrope_pos.iter().flat_map(|p| p.iter().copied()).collect();
        ensure!(mrope.len() == n * 3, "mrope_pos len mismatch");
        self.scratch.d_mrope.write_async(0, bytemuck::cast_slice(&mrope), &self.stream)?;
        let segs: Vec<u32> = batch
            .attn_segments
            .iter()
            .flat_map(|sg| [sg.q_start, sg.q_end, sg.k0_start, sg.k0_end, sg.k1_start, sg.k1_end, sg.pad0, sg.pad1])
            .collect();
        self.scratch.d_segs.write_async(0, bytemuck::cast_slice(&segs), &self.stream)?;
        if prune_last {
            self.scratch
                .d_prune_pos
                .write_async(0, bytemuck::cast_slice(&batch.readout_positions), &self.stream)?;
            let compacted: Vec<u32> = (0..n_ro as u32).collect();
            self.scratch
                .d_readout_pos
                .write_async(0, bytemuck::cast_slice(&compacted), &self.stream)?;
            let mut mrope_last = Vec::with_capacity(n_ro * 3);
            let mut segs_last = Vec::with_capacity(n_ro * 8);
            for (ri, &rpos) in batch.readout_positions.iter().enumerate() {
                mrope_last.extend_from_slice(&batch.mrope_pos[rpos as usize]);
                let owner = batch
                    .attn_segments
                    .iter()
                    .find(|sg| rpos >= sg.q_start && rpos < sg.q_end)
                    .copied()
                    .unwrap_or_else(|| DecisionSegment::new(0, 1, 0, n as u32, 0, 0));
                segs_last.extend_from_slice(&[
                    ri as u32,
                    (ri + 1) as u32,
                    owner.k0_start,
                    owner.k0_end,
                    owner.k1_start,
                    owner.k1_end,
                    0,
                    0,
                ]);
            }
            self.scratch
                .d_mrope_last
                .write_async(0, bytemuck::cast_slice(&mrope_last), &self.stream)?;
            self.scratch
                .d_segs_last
                .write_async(0, bytemuck::cast_slice(&segs_last), &self.stream)?;
        } else {
            self.scratch
                .d_readout_pos
                .write_async(0, bytemuck::cast_slice(&batch.readout_positions), &self.stream)?;
        }

        let ctx_len = batch.gdn_ctx_len;
        let isolated = batch.isolated || ctx_len > 0;
        ensure!(
            !isolated || (ctx_len <= n && ctx_len > 0 && batch.gdn_seg_starts.iter().all(|&st| st >= ctx_len)),
            "invalid isolated GDN layout (ctx_len {ctx_len}, n {n})"
        );
        let gdn_ranges: Vec<(usize, usize)> = batch
            .gdn_seg_starts
            .iter()
            .enumerate()
            .map(|(i, &st)| {
                let en = batch.gdn_seg_starts.get(i + 1).copied().unwrap_or(n);
                (st, en - st)
            })
            .collect();
        let max_gdn_seg = gdn_ranges.iter().map(|&(_, l)| l).max().unwrap_or(0);
        let frame_seg = gdn_seg_frame(n, &gdn_ranges);

        // `Separate` mode never writes GDN state: only re-zero if an earlier `Isolated` call dirtied it.
        if !isolated && self.state_dirty {
            self.conv_state.zero_async(&self.stream)?;
            self.ssm_state.zero_async(&self.stream)?;
            self.state_dirty = false;
        }
        if isolated {
            self.state_dirty = true;
        }

        let res_norm = |h: u64, sub_in: u64, norm_w: u64, m: usize, flags: i32, write_out: bool, h_is_bf16: bool| -> Result<Inputs> {
            // Fast fused path on Blackwell `all_mxfp8`: write `(x_fp8, x_ue8)` directly from
            // `h += bf16(sub)` + RMSNorm (or update BF16 `h` with `skip_out` on the final layer).
            if (h_is_bf16 || (write_out && self.all_mxfp8 && m >= self.mxfp8_min_m)) && (e & 63) == 0 {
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
                return Ok(Inputs { bf16: 0, q8: 0, ds: 0, fp8, ue8 });
            }
            let need_q8 = write_out && need_q8_for(m);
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
            let (fp8, ue8) = if write_out && use_mxfp8_for(m) {
                self.quant_mxfp8(self.scratch.d_xn_bf16.ptr(), m, e)?
            } else {
                (0, 0)
            };
            Ok(Inputs {
                bf16: self.scratch.d_xn_bf16.ptr(),
                q8: if need_q8 { self.scratch.d_xn_q8.ptr() } else { 0 },
                ds: if need_q8 { self.scratch.d_xn_ds.ptr() } else { 0 },
                fp8,
                ue8,
            })
        };

        let mut cur_bf16_h = bf16_h;
        let mut xn = res_norm(self.scratch.d_h.ptr(), 0, self.layers[0].attn_norm.ptr(), n, 2, true, cur_bf16_h)?;

        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let packed_sec = (q.rope_sections[0].max(0) as u32 & 0xFF)
            | ((q.rope_sections[1].max(0) as u32 & 0xFF) << 8)
            | ((q.rope_sections[2].max(0) as u32 & 0xFF) << 16);
        let max_attn_seg_q = batch
            .attn_segments
            .iter()
            .map(|sg| sg.q_end.saturating_sub(sg.q_start))
            .max()
            .unwrap_or(0);
        let max_q_tiles = (max_attn_seg_q as usize).div_ceil(64).max(1) as u32;
        let sw_gx = ((n_ff / 32) as u32).div_ceil(8).min(64);
        let n_layers = self.layers.len();
        let mut debug_capture: Option<Vec<Vec<f32>>> = None;

        for (il, lyr) in self.layers.iter().enumerate() {
            let is_pruned = il + 1 == n_layers && prune_last;
            let eff_m = if is_pruned { n_ro } else { n };

            match &lyr.mixer {
                Mixer::Gdn { gdn_idx, w_qkv, w_gate, ba, conv_w, ssm_dt, ssm_a, ssm_norm, w_out } => {
                    let split_qkvz = w_gate.is_some();
                    self.launch_lin(w_qkv, xn, self.scratch.d_qkv.ptr(), n, 0)?;
                    if let Some(wg) = w_gate {
                        self.launch_lin(wg, xn, self.scratch.d_z.ptr(), n, 0)?;
                    }
                    let split_ba = match ba {
                        Ba::Fused(w) => {
                            self.launch_lin(w, xn, self.scratch.d_ba.ptr(), n, 1)?;
                            false
                        }
                        Ba::Split(wb, wa) => {
                            self.launch_lin(wb, xn, self.scratch.d_ba.ptr(), n, 1)?;
                            self.launch_lin(wa, xn, self.scratch.d_ba.ptr() + (n * nv * 4) as u64, n, 1)?;
                            true
                        }
                    };
                    let mut ga = Q4GdnArgs {
                        qkvz: self.scratch.d_qkv.ptr(),
                        ba: self.scratch.d_ba.ptr(),
                        conv_w: conv_w.ptr(),
                        conv_state: self.conv_state.ptr(),
                        ssm_dt: ssm_dt.ptr(),
                        ssm_a: ssm_a.ptr(),
                        ssm_norm: ssm_norm.ptr(),
                        qkv_silu: self.scratch.d_qkv_silu.ptr(),
                        gb: self.scratch.d_gb.ptr(),
                        gdn_state: self.ssm_state.ptr(),
                        delta_out: self.scratch.d_delta_out.ptr(),
                        out_bf16: self.scratch.d_gdn_bf16.ptr(),
                        out_q8: 0,
                        out_ds: 0,
                        frame: self.scratch.d_frame.ptr(),
                        m: n as i32,
                        gdn_idx: *gdn_idx as i32,
                        n_gdn: self.n_gdn as i32,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: 128 | if split_qkvz { GDN_FLAG_SPLIT } else { 0 },
                        flags: 0,
                        eps,
                        row_slot: 0,
                        row_pos: 0,
                        kv_slot_stride: 0,
                    };
                    if isolated {
                        let conv_bytes = (cd * 3 * 4) as u64;
                        let ssm_bytes = (nv * 128 * 128 * 4) as u64;
                        crate::runtime::memset_zero_async(
                            self.conv_state.ptr() + (*gdn_idx as u64) * conv_bytes,
                            conv_bytes as usize,
                            &self.stream,
                        )?;
                        crate::runtime::memset_zero_async(
                            self.ssm_state.ptr() + (*gdn_idx as u64) * ssm_bytes,
                            ssm_bytes as usize,
                            &self.stream,
                        )?;
                        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&GDN_FRAME_CTX), &self.stream)?;
                        self.launch_gdn_scan(&ga, ctx_len, 1, ctx_len, split_ba, split_qkvz, false)?;
                    }
                    if isolated || !gdn_ranges.is_empty() {
                        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame_seg), &self.stream)?;
                        self.launch_gdn_scan(&ga, n, n_gdn_segs as u32, max_gdn_seg, split_ba, split_qkvz, true)?;
                    }
                    let gdn_mxfp8 = use_mxfp8_for(n) && w_out.mxfp8_q8_sm120.is_some();
                    let gdn_need_q8 = !gdn_mxfp8 && !matches!(w_out.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
                    let vd = q.d_inner as usize;
                    let gdn_x = if gdn_mxfp8 {
                        let fp8 = self.scratch.d_x_fp8.as_ref().context("missing d_x_fp8")?.ptr();
                        let ue8 = self.scratch.d_x_ue8.as_ref().context("missing d_x_ue8")?.ptr();
                        let m_pad8 = (n + 7) & !7;
                        let mut ng = AsrOpArgs {
                            b0: self.scratch.d_delta_out.ptr(),
                            b1: if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() },
                            b2: ssm_norm.ptr(),
                            b3: fp8,
                            b4: ue8,
                            a0: n as u32,
                            a1: nv as u32,
                            a2: (if split_qkvz { vd } else { cd + vd }) as u32,
                            a3: (if split_qkvz { 0 } else { cd }) as u32,
                            a4: 1,
                            f0: eps,
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch(
                                "pplx_gdn_norm_gate_bf16",
                                &LaunchConfig::new([nv as u32, m_pad8 as u32, 1], [64, 1, 1], &self.stream),
                                &mut ng,
                            )?;
                        }
                        Inputs { bf16: 0, q8: 0, ds: 0, fp8, ue8 }
                    } else {
                        let mut ng = AsrOpArgs {
                            b0: self.scratch.d_delta_out.ptr(),
                            b1: if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() },
                            b2: ssm_norm.ptr(),
                            b3: self.scratch.d_gdn_bf16.ptr(),
                            b4: if gdn_need_q8 { self.scratch.d_gdn_q8.ptr() } else { 0 },
                            b5: if gdn_need_q8 { self.scratch.d_gdn_ds.ptr() } else { 0 },
                            a0: n as u32,
                            a1: nv as u32,
                            a2: (if split_qkvz { vd } else { cd + vd }) as u32,
                            a3: (if split_qkvz { 0 } else { cd }) as u32,
                            a4: 0,
                            f0: eps,
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch(
                                "pplx_gdn_norm_gate_bf16",
                                &LaunchConfig::new([nv as u32, n as u32, 1], [64, 1, 1], &self.stream),
                                &mut ng,
                            )?;
                        }
                        Inputs {
                            bf16: self.scratch.d_gdn_bf16.ptr(),
                            q8: if gdn_need_q8 { self.scratch.d_gdn_q8.ptr() } else { 0 },
                            ds: if gdn_need_q8 { self.scratch.d_gdn_ds.ptr() } else { 0 },
                            fp8: 0,
                            ue8: 0,
                        }
                    };
                    self.launch_lin(w_out, gdn_x, self.scratch.d_sub.ptr(), n, 0)?;

                    if self.debug_tap && il == 0 {
                        self.stream.synchronize()?;
                        let rd = |b: &DeviceBuffer, len: usize| -> Result<Vec<f32>> {
                            let mut v = vec![0.0f32; len];
                            if b.len() >= len * 4 && len > 0 {
                                b.read(0, bytemuck::cast_slice_mut(&mut v))?;
                            }
                            Ok(v)
                        };
                        let bf = |b: &DeviceBuffer, len: usize| -> Result<Vec<f32>> {
                            let mut raw = vec![0u16; len];
                            b.read(0, bytemuck::cast_slice_mut(&mut raw))?;
                            Ok(raw.iter().map(|&x| half::bf16::from_bits(x).to_f32()).collect())
                        };
                        let mut o = Vec::new();
                        o.push(bf(&self.scratch.d_qkv, n * cd)?);
                        if split_qkvz {
                            o.push(bf(&self.scratch.d_z, n * vd)?);
                        }
                        o.push(rd(&self.scratch.d_qkv_silu, n * cd)?);
                        o.push(rd(&self.scratch.d_ba, n * 2 * nv)?);
                        o.push(rd(&self.scratch.d_gb, n * 2 * nv)?);
                        o.push(rd(&self.scratch.d_delta_out, n * vd)?);
                        o.push(bf(&self.scratch.d_gdn_bf16, n * vd)?);
                        o.push(bf(&self.scratch.d_sub, n * e)?);
                        o.push(rd(conv_w, cd * 4)?);
                        o.push(rd(&self.conv_state, 3 * cd)?);
                        debug_capture = Some(o);
                    }
                }
                Mixer::Attn { w_q, w_k, w_v, q_norm, k_norm, w_out } => {
                    // K, V always run on all `n` tokens (BF16 outputs halve DRAM traffic).
                    self.launch_lin(w_k, xn, self.scratch.d_k_bf16.ptr(), n, 0)?;
                    self.launch_lin(w_v, xn, self.scratch.d_v_bf16.ptr(), n, 0)?;
                    let mut kvp = AsrOpArgs {
                        b0: self.scratch.d_k_bf16.ptr(),
                        b1: self.scratch.d_v_bf16.ptr(),
                        b2: k_norm.ptr(),
                        b3: self.scratch.d_mrope.ptr(),
                        b4: self.scratch.d_k_f16.ptr(),
                        b5: self.scratch.d_v_f16.ptr(),
                        a0: nkv as u32,
                        a1: hd as u32,
                        a2: q.rope_dims,
                        a3: packed_sec,
                        f0: eps,
                        f1: q.rope_base,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "pplx_kv_norm_mrope_f16",
                            &LaunchConfig::new([nkv as u32, n as u32, 1], [256, 1, 1], &self.stream),
                            &mut kvp,
                        )?;
                    }

                    // On the final attention layer (`prune_last`), compact `d_h` to only the `n_ro`
                    // readout rows (promoting to F32 if `cur_bf16_h`) and re-norm them so Q,
                    // attention, O, and MLP run on `n_ro` rows.
                    let q_xn = if is_pruned {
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
                                &LaunchConfig::new([((e / 4) as u32).div_ceil(256), n_ro as u32, 1], [256, 1, 1], &self.stream),
                                &mut ga,
                            )?;
                        }
                        copy_dtod_async(
                            self.scratch.d_h.ptr(),
                            self.scratch.d_readout_out.ptr(),
                            n_ro * e * 4,
                            &self.stream,
                        )?;
                        cur_bf16_h = false;
                        res_norm(self.scratch.d_h.ptr(), 0, lyr.attn_norm.ptr(), n_ro, 2, true, false)?
                    } else {
                        xn
                    };

                    self.launch_lin(w_q, q_xn, self.scratch.d_q_bf16.ptr(), eff_m, 0)?;
                    let mut qp = AsrOpArgs {
                        b0: self.scratch.d_q_bf16.ptr(),
                        b1: q_norm.ptr(),
                        b2: if is_pruned { self.scratch.d_mrope_last.ptr() } else { self.scratch.d_mrope.ptr() },
                        b3: self.scratch.d_q_f16.ptr(),
                        b4: self.scratch.d_gate_f16.ptr(),
                        a0: nh as u32,
                        a1: hd as u32,
                        a2: q.rope_dims,
                        a3: packed_sec,
                        f0: eps,
                        f1: q.rope_base,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "pplx_q_norm_mrope_gate_f16",
                            &LaunchConfig::new([nh as u32, eff_m as u32, 1], [256, 1, 1], &self.stream),
                            &mut qp,
                        )?;
                    }
                    let out_needs_q8 = !matches!(w_out.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32)
                        && !(use_mxfp8_for(eff_m) && w_out.mxfp8_q8_sm120.is_some());
                    let fa_bf16 = !out_needs_q8;
                    let (fa_segs_ptr, fa_n_segs, fa_q_tiles) = if is_pruned {
                        (self.scratch.d_segs_last.ptr(), n_ro as u32, 1u32)
                    } else {
                        (self.scratch.d_segs.ptr(), n_attn_segs as u32, max_q_tiles)
                    };
                    let mut fa = AsrOpArgs {
                        b0: self.scratch.d_q_f16.ptr(),
                        b1: self.scratch.d_k_f16.ptr(),
                        b2: self.scratch.d_v_f16.ptr(),
                        b3: self.scratch.d_gate_f16.ptr(),
                        b4: fa_segs_ptr,
                        b5: if fa_bf16 { self.scratch.d_xn_bf16.ptr() } else { self.scratch.d_attn_f32.ptr() },
                        a0: n as u32,
                        a1: nh as u32,
                        a2: nkv as u32,
                        a3: fa_n_segs,
                        a4: if is_pruned { n_ro as u32 } else { 0 },
                        a5: u32::from(fa_bf16),
                        f0: attn_scale,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "pplx_seg_fa_hmma_d256",
                            &LaunchConfig {
                                smem: FA_SMEM,
                                ..LaunchConfig::new([fa_q_tiles, nh as u32, fa_n_segs], [128, 1, 1], &self.stream)
                            },
                            &mut fa,
                        )?;
                    }
                    let o_x = if out_needs_q8 {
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
                        Inputs {
                            bf16: self.scratch.d_xn_bf16.ptr(),
                            q8: self.scratch.d_xn_q8.ptr(),
                            ds: self.scratch.d_xn_ds.ptr(),
                            fp8: 0,
                            ue8: 0,
                        }
                    } else {
                        let (fp8, ue8) = if use_mxfp8_for(eff_m) && w_out.mxfp8_q8_sm120.is_some() {
                            self.quant_mxfp8(self.scratch.d_xn_bf16.ptr(), eff_m, qd)?
                        } else {
                            (0, 0)
                        };
                        Inputs { bf16: self.scratch.d_xn_bf16.ptr(), q8: 0, ds: 0, fp8, ue8 }
                    };
                    self.launch_lin(w_out, o_x, self.scratch.d_sub.ptr(), eff_m, 0)?;
                }
            }

            // Residual add (`h += bf16(sub)`) + post_attention_norm -> d_xn; BF16 gate+up -> SwiGLU -> down
            xn = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), lyr.post_norm.ptr(), eff_m, 1, true, cur_bf16_h)?;
            let up_ptr = match &lyr.w_gate_up {
                FfnGateUp::Fused(w) => {
                    self.launch_lin(w, xn, self.scratch.d_gate_up.ptr(), eff_m, 0)?;
                    0u64
                }
                FfnGateUp::Split(wg, wu) => {
                    let up = self.scratch.d_gate_up.ptr() + (eff_m * n_ff * 2) as u64;
                    self.launch_lin(wg, xn, self.scratch.d_gate_up.ptr(), eff_m, 0)?;
                    self.launch_lin(wu, xn, up, eff_m, 0)?;
                    up
                }
            };
            let down_mxfp8 = use_mxfp8_for(eff_m) && lyr.w_down.mxfp8_q8_sm120.is_some() && (n_ff & 63) == 0;
            let sw_x = if down_mxfp8 {
                let fp8 = self.scratch.d_x_fp8.as_ref().context("missing d_x_fp8")?.ptr();
                let ue8 = self.scratch.d_x_ue8.as_ref().context("missing d_x_ue8")?.ptr();
                let m_pad8 = (eff_m + 7) & !7;
                let sw_gx_64 = ((n_ff / 64) as u32).div_ceil(8).min(64);
                let mut swa = AsrOpArgs {
                    b0: self.scratch.d_gate_up.ptr(),
                    b1: up_ptr,
                    b2: fp8,
                    b3: ue8,
                    a0: eff_m as u32,
                    a1: n_ff as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_swiglu_bf16_mxfp8",
                        &LaunchConfig::new([sw_gx_64, m_pad8 as u32, 1], [256, 1, 1], &self.stream),
                        &mut swa,
                    )?;
                }
                Inputs { bf16: 0, q8: 0, ds: 0, fp8, ue8 }
            } else {
                let down_needs_q8 = !matches!(lyr.w_down.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
                let mut swa = AsrOpArgs {
                    b0: self.scratch.d_gate_up.ptr(),
                    b1: up_ptr,
                    b2: self.scratch.d_sw_bf16.ptr(),
                    b3: if down_needs_q8 { self.scratch.d_sw_q8.ptr() } else { 0 },
                    b4: if down_needs_q8 { self.scratch.d_sw_ds.ptr() } else { 0 },
                    a0: eff_m as u32,
                    a1: n_ff as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "pplx_swiglu_bf16",
                        &LaunchConfig::new([sw_gx, eff_m as u32, 1], [256, 1, 1], &self.stream),
                        &mut swa,
                    )?;
                }
                Inputs {
                    bf16: self.scratch.d_sw_bf16.ptr(),
                    q8: if down_needs_q8 { self.scratch.d_sw_q8.ptr() } else { 0 },
                    ds: if down_needs_q8 { self.scratch.d_sw_ds.ptr() } else { 0 },
                    fp8: 0,
                    ue8: 0,
                }
            };
            self.launch_lin(&lyr.w_down, sw_x, self.scratch.d_sub.ptr(), eff_m, 0)?;

            if il + 1 < n_layers {
                xn = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), self.layers[il + 1].attn_norm.ptr(), eff_m, 1, true, cur_bf16_h)?;
            } else {
                // Final layer: add `d_sub` -> `d_h` without writing unused normed outputs.
                let _ = res_norm(self.scratch.d_h.ptr(), self.scratch.d_sub.ptr(), self.out_norm.ptr(), eff_m, 1, false, cur_bf16_h)?;
            }
        }
        if let Some(o) = debug_capture {
            self.debug_out = o;
        }

        // Gather readout positions + final RMSNorm -> [n_ro, e] F32, then host readout dot product.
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
                &LaunchConfig::new([n_ro as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut gnm,
            )?;
        }
        self.stream.synchronize()?;
        let mut hidden = vec![0.0f32; n_ro * e];
        self.scratch
            .d_readout_out
            .read(0, bytemuck::cast_slice_mut(&mut hidden))?;
        let n_codes = readout_weights_f32.len() / e;
        let mut out = Vec::with_capacity(n_ro);
        for h in hidden.chunks_exact(e) {
            let mut row = Vec::with_capacity(n_codes);
            for c in 0..n_codes {
                let w = &readout_weights_f32[c * e..(c + 1) * e];
                let mut acc = 0.0f64;
                for j in 0..e {
                    acc += (h[j] as f64) * (w[j] as f64);
                }
                row.push(acc as f32);
            }
            out.push(row);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gdn_scan(
        &self,
        ga: &Q4GdnArgs,
        m: usize,
        n_segs: u32,
        max_seg: usize,
        split_ba: bool,
        split_qkvz: bool,
        segmented: bool,
    ) -> Result<()> {
        let stream = &self.stream;
        let nv = ga.n_v_heads as u32;
        let nk = ga.n_k_heads as usize;
        let n_heads = (2 * nk + nv as usize) as u32;
        let cd = (n_heads as usize) * 128;
        let qkv_stride = if split_qkvz { cd } else { cd + (nv as usize) * 128 };
        let mut cv = AsrOpArgs {
            b0: ga.qkvz,
            b1: ga.conv_w,
            b2: ga.conv_state,
            b3: ga.qkv_silu,
            b4: ga.frame,
            a0: m as u32,
            a1: (nk as u32) | (nv << 16),
            a2: (ga.gdn_idx as u32) | ((ga.n_gdn as u32) << 16),
            a3: u32::from(split_qkvz),
            f0: ga.eps,
            ..Default::default()
        };
        let mut gb = AsrOpArgs {
            b0: ga.ba,
            b1: ga.ssm_dt,
            b2: ga.ssm_a,
            b3: ga.gb,
            a0: m as u32,
            a1: nv,
            a2: u32::from(split_ba),
            ..Default::default()
        };
        let mut a = *ga;
        a.m = m as i32;
        unsafe {
            let gy = (if segmented { max_seg } else { m }).div_ceil(16) as u32;
            self.kernels.launch(
                "pplx_gdn_conv_silu_qk_norm_bf16",
                &LaunchConfig::new([n_heads, gy, n_segs], [128, 1, 1], stream),
                &mut cv,
            )?;
            if !segmented {
                let mut tl = AsrOpArgs {
                    b0: ga.qkvz,
                    b1: ga.conv_state,
                    b2: ga.frame,
                    a0: m as u32,
                    a1: cd as u32,
                    a2: qkv_stride as u32,
                    a3: (ga.gdn_idx as u32) | ((ga.n_gdn as u32) << 16),
                    ..Default::default()
                };
                self.kernels.launch(
                    "pplx_gdn_conv_state_tail_bf16",
                    &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut tl,
                )?;
            }
            self.kernels.launch(
                "pplx_gdn_gb_only",
                &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], stream),
                &mut gb,
            )?;
            a.d_state = 128;
            self.kernels.launch(
                "q4_gdn_chunk16_tc",
                &LaunchConfig::new([nv, 4, n_segs], [128, 1, 1], stream),
                &mut a,
            )?;
        }
        Ok(())
    }

    fn ensure_scratch(&mut self, n_tok: usize, n_segs: usize, n_ro: usize) -> Result<()> {
        let s = &self.scratch;
        if n_tok <= s.cap_tok && n_segs <= s.cap_segs && n_ro <= s.cap_ro {
            return Ok(());
        }
        let cap_tok = n_tok.max(s.cap_tok).next_power_of_two();
        let cap_segs = n_segs.max(s.cap_segs).next_power_of_two();
        let cap_ro = n_ro.max(s.cap_ro).next_power_of_two();
        self.scratch = alloc_scratch(
            &self.ctx,
            self.cfg.qwen35.n_embd as usize,
            n_ff_of(&self.cfg)?,
            &self.cfg.qwen35,
            cap_tok,
            cap_segs,
            cap_ro,
            self.has_mxfp8,
        )?;
        Ok(())
    }
}

enum EvalInput<'a> {
    Embeds(&'a [f32]),
    Ids(&'a [u32]),
}

#[allow(clippy::too_many_arguments)]
fn alloc_scratch(
    ctx: &Context,
    e: usize,
    n_ff: usize,
    q: &model::qwen35::Qwen35Config,
    cap_tok: usize,
    cap_segs: usize,
    cap_ro: usize,
    has_mxfp8: bool,
) -> Result<Scratch> {
    let nh = q.head_count as usize;
    let nkv = q.head_count_kv as usize;
    let hd = q.head_dim as usize;
    let nv = q.dt_rank as usize;
    let vd = q.d_inner as usize;
    let cd = q.conv_dim() as usize;
    let qd = nh * hd;
    let a = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(64).next_multiple_of(256));
    let max_act_dim = e.max(n_ff).max(qd).max(vd);
    let m_pad8 = (cap_tok + 7) & !7;
    let (d_x_fp8, d_x_ue8) = if has_mxfp8 {
        (Some(a(m_pad8 * max_act_dim)?), Some(a(m_pad8 * (max_act_dim / 16))?))
    } else {
        (None, None)
    };
    Ok(Scratch {
        cap_tok,
        cap_segs,
        cap_ro,
        d_h: a(cap_tok * e * 4)?,
        d_sub: a(cap_tok * e * 2)?,
        d_xn_bf16: a(cap_tok * max_act_dim * 2)?,
        d_xn_q8: a(cap_tok * max_act_dim)?,
        d_xn_ds: a(cap_tok * (max_act_dim / 16) * 8)?,
        d_x_fp8,
        d_x_ue8,
        d_tokens: a(cap_tok * 4)?,
        d_attn_f32: a(cap_tok * qd * 4)?,
        d_q_bf16: a(cap_tok * nh * 2 * hd * 2)?,
        d_k_bf16: a(cap_tok * nkv * hd * 2)?,
        d_v_bf16: a(cap_tok * nkv * hd * 2)?,
        d_q_f16: a(cap_tok * qd * 2)?,
        d_gate_f16: a(cap_tok * qd * 2)?,
        d_k_f16: a(cap_tok * nkv * hd * 2)?,
        d_v_f16: a(cap_tok * nkv * hd * 2)?,
        d_gate_up: a(cap_tok * 2 * n_ff * 2)?,
        d_sw_bf16: a(cap_tok * n_ff * 2)?,
        d_sw_q8: a(cap_tok * n_ff)?,
        d_sw_ds: a(cap_tok * (n_ff / 16) * 8)?,
        // BF16 `qkv` and `z` (halves GDN projection write + conv/gate read traffic).
        d_qkv: a(cap_tok * cd * 2)?,
        d_z: a(cap_tok * vd * 2)?,
        d_qkv_silu: a(cap_tok * cd * 4)?,
        d_ba: a(cap_tok * 2 * nv * 4)?,
        d_gb: a(cap_tok * 2 * nv * 4)?,
        d_delta_out: a(cap_tok * vd * 4)?,
        d_gdn_bf16: a(cap_tok * vd * 2)?,
        d_gdn_q8: a(cap_tok * vd)?,
        d_gdn_ds: a(cap_tok * (vd / 16) * 8)?,
        d_mrope: a(cap_tok * 3 * 4)?,
        d_mrope_last: a(cap_ro * 3 * 4)?,
        d_segs: a(cap_segs * 32)?,
        d_segs_last: a(cap_ro * 32)?,
        d_frame: a((4 + cap_tok + 2 * cap_segs) * 4)?,
        d_prune_pos: a(cap_ro * 4)?,
        d_readout_pos: a(cap_ro * 4)?,
        d_readout_out: a(cap_ro * e * 4)?,
        d_splitk: a(cap_tok.min(2048) * 128 * 1024)?,
    })
}
