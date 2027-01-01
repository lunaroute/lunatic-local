//! Native zero-`cuBLAS` CUDA forward-pass engine for Perplexity `pplx-decider-v4`
//! (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B) on NVIDIA DGX Spark (`GB10`, `sm_121a`).
//!
//! Mirrors the Metal / Vulkan `PplxDeciderGpu` forward pass on the CUDA crate's kernels:
//! - `.qsc` projections through `QscLinear` (all formats; batch-invariant prequant launches)
//! - GDN layers through the standalone Qwen3.5 GDN kernels (`q4_gdn_conv_silu*`, `q4_gdn_qk_norm_gb`,
//!   `q4_gdn_chunk16_tc`, `q4_gdn_norm_gate_q8`): `Separate` mode runs every unit as a read-only
//!   segment from the zero state; `Isolated` mode primes state slot 0 on the context once per layer,
//!   then restarts every question from it (the segmented protocol `Qwen35Cuda` uses for decisions)
//! - Non-causal output-gated full attention through `pplx_seg_fa_hmma_d256` fed by the
//!   `pplx_{q,kv}_norm_mrope_*` Q/K RMSNorm + partial 3D M-RoPE prep kernels
//! - `fl_res_add_rmsnorm_q8` / `fl_swiglu_q8` / `nd_f32_to_bf16_q8` / `nd_gather_rmsnorm_f32`
//! - Readout dot product on the host (identical to Metal / Vulkan); zero persistent KV cache

use anyhow::{Context as _, Result, ensure};
use gguf::Gguf;
use model::pplx_decider::{PackedPplxBatch, PplxDeciderConfig};
use model::qwen35::Qwen35Ffn;
use quant::{Canonical, dequant_row};
use sidecar::Sidecar;
use std::time::Instant;

use crate::params::{AsrOpArgs, FlintElemArgs, FlintMoeArgs, Q4GdnArgs};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};

/// Dynamic shared memory of `pplx_seg_fa_hmma_d256`: `(BQ + 4 * BK) * 264 * 2` bytes.
pub const FA_SMEM: u32 = (64 + 4 * 32) * 264 * 2;
/// `d_state` flag (`0x10000`): the GDN kernels read a split operand — `ba` as two `[m, nv]`
/// planes (beta, alpha) for `q4_gdn_qk_norm_gb`, or the gate `z` from a separate buffer for
/// `q4_gdn_norm_gate_q8` instead of packed after `qkv`.
const GDN_FLAG_SPLIT: i32 = 0x10000;

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon =
        Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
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
    let opt = if (sc_f32 - 1.0).abs() > 1e-7 {
        Some(sc_f32)
    } else {
        None
    };
    QscLinear::upload_full(ctx, sc, name, opt, true)
}

/// `ssm_beta` + `ssm_alpha`: one merged `[2 * nv, e]` matrix (rows: beta, then alpha) when the
/// `.qsc` holds them separately with matching scales, a pre-fused `ssm_beta_alpha` tensor, or two
/// separate projections written to two `[m, nv]` planes.
enum Ba {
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
    w_gate: QscLinear,
    w_up: QscLinear,
    w_down: QscLinear,
}

struct Inputs {
    bf16: u64,
    q8: u64,
    ds: u64,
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
    d_attn_f32: DeviceBuffer,
    d_q_f32: DeviceBuffer,
    d_k_f32: DeviceBuffer,
    d_v_f32: DeviceBuffer,
    d_q_f16: DeviceBuffer,
    d_gate_f16: DeviceBuffer,
    d_k_f16: DeviceBuffer,
    d_v_f16: DeviceBuffer,
    d_gate_f32: DeviceBuffer,
    d_up_f32: DeviceBuffer,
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
    d_segs: DeviceBuffer,
    d_frame: DeviceBuffer,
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
    layers: Vec<Layer>,
    n_gdn: usize,
    out_norm: DeviceBuffer,
    /// State slot 0 for every GDN layer: conv `[n_gdn][conv_dim * 3]`, SSM `[n_gdn][nv][128][128]` F32.
    conv_state: DeviceBuffer,
    ssm_state: DeviceBuffer,
    scratch: Scratch,
    /// Debug tap: when set, `eval_readouts` copies layer 0's GDN intermediates (F32: `qkv`, `z`,
    /// `qkv_silu` after the Q/K norm, `ba`, `gb`, `delta_out`, gated `gdn_bf16`) here.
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

/// GDN segment frame: `[pos0 = 0, slot = 0, stab, flags = 16 (seg_mode), per-token positions (n_tok), (off, len) * n_segs]`.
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

/// Non-segmented frame over `[0..m)` on state slot 0 (writes the final state back).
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
        ensure!(
            q.d_state == 128,
            "pplx-decider-v4 CUDA expects d_state == 128, got {}",
            q.d_state
        );
        ensure!(
            q.head_dim == 256,
            "pplx-decider-v4 CUDA expects head_dim == 256, got {}",
            q.head_dim
        );
        ensure!(
            q.conv_kernel == 4,
            "pplx-decider-v4 CUDA expects conv_kernel == 4, got {}",
            q.conv_kernel
        );
        let e = q.n_embd as usize;
        let n_ff = n_ff_of(cfg)?;
        ensure!(
            e % 32 == 0 && n_ff % 32 == 0,
            "n_embd and n_ff must be multiples of 32"
        );
        let conv_dim = q.conv_dim() as usize;

        let out_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let mut layers = Vec::with_capacity(q.n_layer() as usize);
        let mut n_gdn = 0usize;
        for il in 0..q.n_layer() as usize {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let post_norm = upload_f32_dev(
                &ctx,
                &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?,
            )?;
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
                            if (beta_sc - 1.0).abs() > 1e-7 {
                                Some(beta_sc)
                            } else {
                                None
                            },
                            true,
                        )?
                    } else {
                        None
                    };
                    match merged {
                        Some(w) => Ba::Fused(w),
                        None => Ba::Split(
                            upload_qsc(&ctx, g, sc, &beta_name)?,
                            upload_qsc(&ctx, g, sc, &alpha_name)?,
                        ),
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
                    q_norm: upload_f32_dev(
                        &ctx,
                        &dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?,
                    )?,
                    k_norm: upload_f32_dev(
                        &ctx,
                        &dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?,
                    )?,
                    w_out: upload_qsc(&ctx, g, sc, &pfx("attn_output.weight"))?,
                }
            };
            layers.push(Layer {
                attn_norm,
                post_norm,
                mixer,
                w_gate: upload_qsc(&ctx, g, sc, &pfx("ffn_gate.weight"))?,
                w_up: upload_qsc(&ctx, g, sc, &pfx("ffn_up.weight"))?,
                w_down: upload_qsc(&ctx, g, sc, &pfx("ffn_down.weight"))?,
            });
        }
        let nv = q.dt_rank as usize;
        let conv_state = DeviceBuffer::alloc(&ctx, n_gdn * conv_dim * 3 * 4)?;
        let ssm_state = DeviceBuffer::alloc(&ctx, n_gdn * nv * 128 * 128 * 4)?;
        let scratch = alloc_scratch(&ctx, e, n_ff, q, 1024, 64, 64)?;

        eprintln!(
            "PplxDeciderCuda loaded ({device_name} {}): {}L pplx-decider-v4 (E={}, {}H/{}KV x {}D, {} GDN, {} codes) in {:.0} ms",
            sm.arch_name(),
            q.n_layer(),
            e,
            q.head_count,
            q.head_count_kv,
            q.head_dim,
            n_gdn,
            cfg.codes.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        // Re-open the GGUF (mmap) so `embed_tokens` works without the caller keeping it alive.
        let gguf = Gguf::open(&g.path)?;
        Ok(Self {
            cfg: cfg.clone(),
            max_ctx,
            device_name,
            gguf,
            ctx,
            stream,
            kernels,
            layers,
            n_gdn,
            out_norm,
            conv_state,
            ssm_state,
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
        format!("cuda TP=1 ({}), pplx-decider-v4", self.device_name)
    }

    /// Exact host-side `token_embd` row lookup (same as `PplxDeciderGpu::embed_tokens`).
    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let e = self.cfg.qwen35.n_embd as usize;
        let name = "token_embd.weight";
        let t = self
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == name)
            .context("missing token_embd.weight")?;
        let canon =
            Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
        let row_bytes = (e / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let vocab = t.dims.get(1).copied().unwrap_or(1) as usize;
        let raw = self.gguf.tensor_bytes(name)?;
        let mut out = vec![0.0f32; ids.len() * e];
        for (i, &id) in ids.iter().enumerate() {
            let tid = id as usize;
            ensure!(tid < vocab, "token id {tid} out of range (vocab={vocab})");
            let off = tid * row_bytes;
            dequant_row(
                canon,
                &raw[off..off + row_bytes],
                &mut out[i * e..(i + 1) * e],
            );
        }
        Ok(out)
    }

    /// Evaluate `[n_readouts][n_codes]` raw readout logits for a packed batch (same contract as
    /// `PplxDeciderGpu::eval_readouts`, without the GPU handle).
    pub fn eval_readouts(
        &mut self,
        packed_embeds: &[f32],
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let n = batch.n_tokens();
        let n_attn_segs = batch.attn_segments.len();
        let n_ro = batch.readout_positions.len();
        ensure!(
            n > 0 && n_attn_segs > 0 && n_ro > 0,
            "empty pplx-decider batch"
        );
        let e = self.cfg.qwen35.n_embd as usize;
        ensure!(
            packed_embeds.len() == n * e,
            "packed_embeds len {} != {n} * {e}",
            packed_embeds.len()
        );
        let n_gdn_segs = batch.gdn_seg_starts.len();
        self.ctx.bind()?;
        self.ensure_scratch(n, n_attn_segs.max(n_gdn_segs), n_ro)?;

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
        let norm_tpb: u32 = if e >= 4096 {
            1024
        } else if e >= 1024 {
            512
        } else {
            256
        };
        let s = &self.scratch;
        let stream = &self.stream;

        let lin = |w: &QscLinear, x: &Inputs, out: u64, m: usize, mode: i32| -> Result<()> {
            let sk = Some((s.d_splitk.ptr(), s.d_splitk.len()));
            w.launch_prequant_bat_invariant(
                &self.kernels,
                stream,
                x.bf16,
                x.q8,
                x.ds,
                out,
                m,
                mode,
                sk,
            )
        };
        let xn = Inputs {
            bf16: s.d_xn_bf16.ptr(),
            q8: s.d_xn_q8.ptr(),
            ds: s.d_xn_ds.ptr(),
        };
        let gdn_x = Inputs {
            bf16: s.d_gdn_bf16.ptr(),
            q8: s.d_gdn_q8.ptr(),
            ds: s.d_gdn_ds.ptr(),
        };
        let sw_x = Inputs {
            bf16: s.d_sw_bf16.ptr(),
            q8: s.d_sw_q8.ptr(),
            ds: s.d_sw_ds.ptr(),
        };
        let res_norm = |h: u64, sub_in: u64, norm_w: u64, m: usize, flags: i32| -> Result<()> {
            let mut a = FlintElemArgs {
                h,
                sub_in,
                norm_w,
                out_bf16: s.d_xn_bf16.ptr(),
                out_q8: s.d_xn_q8.ptr(),
                out_ds: s.d_xn_ds.ptr(),
                m: m as i32,
                dim: e as i32,
                flags,
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "fl_res_add_rmsnorm_q8",
                    &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], stream),
                    &mut a,
                )
            }
        };

        // Inputs
        s.d_h
            .write_async(0, bytemuck::cast_slice(packed_embeds), stream)?;
        let mrope: Vec<u32> = batch
            .mrope_pos
            .iter()
            .flat_map(|p| p.iter().copied())
            .collect();
        ensure!(mrope.len() == n * 3, "mrope_pos len mismatch");
        s.d_mrope
            .write_async(0, bytemuck::cast_slice(&mrope), stream)?;
        let segs: Vec<u32> = batch
            .attn_segments
            .iter()
            .map(|sg| {
                [
                    sg.q_start,
                    sg.q_end,
                    sg.k0_start,
                    sg.k0_end,
                    sg.k1_start,
                    sg.k1_end,
                    sg.pad0,
                    sg.pad1,
                ]
            })
            .flatten()
            .collect();
        s.d_segs
            .write_async(0, bytemuck::cast_slice(&segs), stream)?;
        s.d_readout_pos
            .write_async(0, bytemuck::cast_slice(&batch.readout_positions), stream)?;

        // GDN ranges: `Separate` -> every unit (`gdn_seg_starts[i]..next`) from the zero state;
        // `Isolated` -> context `0..ctx_len` once, then every question range from the context state.
        let ctx_len = batch.gdn_ctx_len;
        let isolated = batch.isolated || ctx_len > 0;
        ensure!(
            !isolated
                || (ctx_len <= n
                    && ctx_len > 0
                    && batch.gdn_seg_starts.iter().all(|&st| st >= ctx_len)),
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

        // Layer-0 attn_norm (no residual yet)
        res_norm(s.d_h.ptr(), 0, self.layers[0].attn_norm.ptr(), n, 2)?;
        // Slot 0 starts at zero: `Separate` segments never write it, `Isolated` re-primes it per layer.
        self.conv_state.zero_async(stream)?;
        self.ssm_state.zero_async(stream)?;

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
        for (il, lyr) in self.layers.iter().enumerate() {
            match &lyr.mixer {
                Mixer::Gdn {
                    gdn_idx,
                    w_qkv,
                    w_gate,
                    ba,
                    conv_w,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    w_out,
                } => {
                    let split_qkvz = w_gate.is_some();
                    lin(w_qkv, &xn, s.d_qkv.ptr(), n, 1)?;
                    if let Some(wg) = w_gate {
                        lin(wg, &xn, s.d_z.ptr(), n, 1)?;
                    }
                    let split_ba = match ba {
                        Ba::Fused(w) => {
                            lin(w, &xn, s.d_ba.ptr(), n, 1)?;
                            false
                        }
                        Ba::Split(wb, wa) => {
                            lin(wb, &xn, s.d_ba.ptr(), n, 1)?;
                            lin(wa, &xn, s.d_ba.ptr() + (n * nv * 4) as u64, n, 1)?;
                            true
                        }
                    };
                    let mut ga = Q4GdnArgs {
                        qkvz: s.d_qkv.ptr(),
                        ba: s.d_ba.ptr(),
                        conv_w: conv_w.ptr(),
                        conv_state: self.conv_state.ptr(),
                        ssm_dt: ssm_dt.ptr(),
                        ssm_a: ssm_a.ptr(),
                        ssm_norm: ssm_norm.ptr(),
                        qkv_silu: s.d_qkv_silu.ptr(),
                        gb: s.d_gb.ptr(),
                        gdn_state: self.ssm_state.ptr(),
                        delta_out: s.d_delta_out.ptr(),
                        out_bf16: s.d_gdn_bf16.ptr(),
                        out_q8: s.d_gdn_q8.ptr(),
                        out_ds: s.d_gdn_ds.ptr(),
                        frame: s.d_frame.ptr(),
                        m: n as i32,
                        gdn_idx: *gdn_idx as i32,
                        n_gdn: self.n_gdn as i32,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        // The conv kernel reads the `split z` flag for its `qkv` row stride.
                        d_state: 128 | if split_qkvz { GDN_FLAG_SPLIT } else { 0 },
                        flags: 0,
                        eps,
                        row_slot: 0,
                        row_pos: 0,
                        kv_slot_stride: 0,
                    };
                    if isolated {
                        // Every layer's context run starts from zero state (slot 0 still holds the
                        // previous GDN layer's final state).
                        let conv_bytes = (cd * 3 * 4) as u64;
                        let ssm_bytes = (nv * 128 * 128 * 4) as u64;
                        crate::runtime::memset_zero_async(
                            self.conv_state.ptr() + (*gdn_idx as u64) * conv_bytes,
                            conv_bytes as usize,
                            stream,
                        )?;
                        crate::runtime::memset_zero_async(
                            self.ssm_state.ptr() + (*gdn_idx as u64) * ssm_bytes,
                            ssm_bytes as usize,
                            stream,
                        )?;
                        s.d_frame
                            .write_async(0, bytemuck::cast_slice(&GDN_FRAME_CTX), stream)?;
                        self.launch_gdn_scan(&ga, ctx_len, 1, max_gdn_seg, split_ba, false)?;
                    }
                    if isolated || !gdn_ranges.is_empty() {
                        s.d_frame
                            .write_async(0, bytemuck::cast_slice(&frame_seg), stream)?;
                        self.launch_gdn_scan(
                            &ga,
                            n,
                            n_gdn_segs as u32,
                            max_gdn_seg,
                            split_ba,
                            true,
                        )?;
                    }
                    // GDN norm + SiLU(z) gate over all tokens (`eps = -eps` selects the SiLU gate for qwen35).
                    ga.qkvz = if split_qkvz {
                        s.d_z.ptr()
                    } else {
                        s.d_qkv.ptr()
                    };
                    ga.d_state = 128 | if split_qkvz { GDN_FLAG_SPLIT } else { 0 };
                    ga.eps = -eps;
                    unsafe {
                        self.kernels.launch(
                            "q4_gdn_norm_gate_q8",
                            &LaunchConfig::new([nv as u32, n as u32, 1], [128, 1, 1], stream),
                            &mut ga,
                        )?;
                    }
                    lin(w_out, &gdn_x, s.d_sub.ptr(), n, 1)?;
                    if self.debug_tap && il == 0 {
                        stream.synchronize()?;
                        let mut rd = |b: &DeviceBuffer, len: usize| -> Result<Vec<f32>> {
                            let mut v = vec![0.0f32; len];
                            if b.len() >= len * 4 && len > 0 {
                                b.read(0, bytemuck::cast_slice_mut(&mut v))?;
                            }
                            Ok(v)
                        };
                        let bf = |b: &DeviceBuffer, len: usize| -> Result<Vec<f32>> {
                            let mut raw = vec![0u16; len];
                            b.read(0, bytemuck::cast_slice_mut(&mut raw))?;
                            Ok(raw
                                .iter()
                                .map(|&x| half::bf16::from_bits(x).to_f32())
                                .collect())
                        };
                        let (cd, vd) = (q.conv_dim() as usize, q.d_inner as usize);
                        let mut o = Vec::new();
                        o.push(rd(&s.d_qkv, n * cd)?);
                        if split_qkvz {
                            o.push(rd(&s.d_z, n * vd)?);
                        }
                        o.push(rd(&s.d_qkv_silu, n * cd)?);
                        o.push(rd(&s.d_ba, n * 2 * nv)?);
                        o.push(rd(&s.d_gb, n * 2 * nv)?);
                        o.push(rd(&s.d_delta_out, n * vd)?);
                        o.push(bf(&s.d_gdn_bf16, n * vd)?);
                        o.push(rd(&s.d_sub, n * e)?);
                        o.push(rd(conv_w, cd * 4)?);
                        o.push(rd(&self.conv_state, 3 * cd)?);
                        self.debug_out = o;
                        let _ = &mut rd;
                    }
                }
                Mixer::Attn {
                    w_q,
                    w_k,
                    w_v,
                    q_norm,
                    k_norm,
                    w_out,
                } => {
                    lin(w_q, &xn, s.d_q_f32.ptr(), n, 1)?;
                    lin(w_k, &xn, s.d_k_f32.ptr(), n, 1)?;
                    lin(w_v, &xn, s.d_v_f32.ptr(), n, 1)?;
                    let mut qp = AsrOpArgs {
                        b0: s.d_q_f32.ptr(),
                        b1: q_norm.ptr(),
                        b2: s.d_mrope.ptr(),
                        b3: s.d_q_f16.ptr(),
                        b4: s.d_gate_f16.ptr(),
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
                            &LaunchConfig::new([nh as u32, n as u32, 1], [256, 1, 1], stream),
                            &mut qp,
                        )?;
                    }
                    let mut kvp = AsrOpArgs {
                        b0: s.d_k_f32.ptr(),
                        b1: s.d_v_f32.ptr(),
                        b2: k_norm.ptr(),
                        b3: s.d_mrope.ptr(),
                        b4: s.d_k_f16.ptr(),
                        b5: s.d_v_f16.ptr(),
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
                            &LaunchConfig::new([nkv as u32, n as u32, 1], [256, 1, 1], stream),
                            &mut kvp,
                        )?;
                    }
                    let mut fa = AsrOpArgs {
                        b0: s.d_q_f16.ptr(),
                        b1: s.d_k_f16.ptr(),
                        b2: s.d_v_f16.ptr(),
                        b3: s.d_gate_f16.ptr(),
                        b4: s.d_segs.ptr(),
                        b5: s.d_attn_f32.ptr(),
                        a0: n as u32,
                        a1: nh as u32,
                        a2: nkv as u32,
                        a3: n_attn_segs as u32,
                        f0: attn_scale,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "pplx_seg_fa_hmma_d256",
                            &LaunchConfig {
                                smem: FA_SMEM,
                                ..LaunchConfig::new(
                                    [max_q_tiles, nh as u32, n_attn_segs as u32],
                                    [128, 1, 1],
                                    stream,
                                )
                            },
                            &mut fa,
                        )?;
                    }
                    let mut q8 = AsrOpArgs {
                        b0: s.d_attn_f32.ptr(),
                        b1: s.d_xn_bf16.ptr(),
                        b2: s.d_xn_q8.ptr(),
                        b3: s.d_xn_ds.ptr(),
                        a0: qd as u32,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch(
                            "nd_f32_to_bf16_q8",
                            &LaunchConfig::new([n as u32, 1, 1], [256, 1, 1], stream),
                            &mut q8,
                        )?;
                    }
                    lin(w_out, &xn, s.d_sub.ptr(), n, 1)?;
                }
            }
            // Residual add (`h += sub`) + post_attention_norm -> d_xn; SwiGLU FFN; residual add
            // + next layer's attn_norm (or the final `output_norm`).
            res_norm(s.d_h.ptr(), s.d_sub.ptr(), lyr.post_norm.ptr(), n, 0)?;
            lin(&lyr.w_gate, &xn, s.d_gate_f32.ptr(), n, 1)?;
            lin(&lyr.w_up, &xn, s.d_up_f32.ptr(), n, 1)?;
            let mut swa = FlintMoeArgs {
                gate_in: s.d_gate_f32.ptr(),
                up_in: s.d_up_f32.ptr(),
                sw_bf16: s.d_sw_bf16.ptr(),
                sw_q8: s.d_sw_q8.ptr(),
                sw_ds: s.d_sw_ds.ptr(),
                m: n as i32,
                dim: n_ff as i32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "fl_swiglu_q8",
                    &LaunchConfig::new([sw_gx, n as u32, 1], [256, 1, 1], stream),
                    &mut swa,
                )?;
            }
            lin(&lyr.w_down, &sw_x, s.d_sub.ptr(), n, 1)?;
            let next_norm = if il + 1 < n_layers {
                self.layers[il + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            res_norm(s.d_h.ptr(), s.d_sub.ptr(), next_norm, n, 0)?;
        }

        // Gather readout positions + final RMSNorm -> [n_ro, e] F32, then the host readout dot product.
        let mut gnm = AsrOpArgs {
            b0: s.d_h.ptr(),
            b1: self.out_norm.ptr(),
            b2: s.d_readout_pos.ptr(),
            b3: s.d_readout_out.ptr(),
            a0: e as u32,
            f0: eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "nd_gather_rmsnorm_f32",
                &LaunchConfig::new([n_ro as u32, 1, 1], [256, 1, 1], stream),
                &mut gnm,
            )?;
        }
        stream.synchronize()?;
        let mut hidden = vec![0.0f32; n_ro * e];
        s.d_readout_out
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

    /// Conv + SiLU, Q/K L2 norm + `(g, beta)` prep and the chunked WY scan over `m` tokens
    /// (`segmented`: every `(off, len)` range in the frame independently, read-only state).
    fn launch_gdn_scan(
        &self,
        ga: &Q4GdnArgs,
        m: usize,
        n_segs: u32,
        max_seg: usize,
        split_ba: bool,
        segmented: bool,
    ) -> Result<()> {
        let stream = &self.stream;
        let nv = ga.n_v_heads as u32;
        let nk = ga.n_k_heads as usize;
        let cd = (2 * nk + nv as usize) * 128;
        let mut a = *ga;
        a.m = m as i32;
        unsafe {
            if segmented {
                self.kernels.launch(
                    "q4_gdn_conv_silu_par",
                    &LaunchConfig::new(
                        [
                            (cd as u32).div_ceil(256),
                            (max_seg as u32).div_ceil(16),
                            n_segs,
                        ],
                        [256, 1, 1],
                        stream,
                    ),
                    &mut a,
                )?;
            } else if m >= 16 {
                self.kernels.launch(
                    "q4_gdn_conv_silu_par",
                    &LaunchConfig::new(
                        [(cd as u32).div_ceil(256), (m as u32).div_ceil(16), 1],
                        [256, 1, 1],
                        stream,
                    ),
                    &mut a,
                )?;
                self.kernels.launch(
                    "q4_gdn_conv_state_tail",
                    &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut a,
                )?;
            } else {
                self.kernels.launch(
                    "q4_gdn_conv_silu",
                    &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut a,
                )?;
            }
            a.d_state = 128 | if split_ba { GDN_FLAG_SPLIT } else { 0 };
            self.kernels.launch(
                "q4_gdn_qk_norm_gb",
                &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], stream),
                &mut a,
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
        )?;
        Ok(())
    }
}

fn alloc_scratch(
    ctx: &Context,
    e: usize,
    n_ff: usize,
    q: &model::qwen35::Qwen35Config,
    cap_tok: usize,
    cap_segs: usize,
    cap_ro: usize,
) -> Result<Scratch> {
    let nh = q.head_count as usize;
    let nkv = q.head_count_kv as usize;
    let hd = q.head_dim as usize;
    let nv = q.dt_rank as usize;
    let vd = q.d_inner as usize;
    let cd = q.conv_dim() as usize;
    let qd = nh * hd;
    let a = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(64).next_multiple_of(256));
    let max_q8_dim = e.max(n_ff).max(qd).max(vd);
    Ok(Scratch {
        cap_tok,
        cap_segs,
        cap_ro,
        d_h: a(cap_tok * e * 4)?,
        d_sub: a(cap_tok * e * 4)?,
        d_xn_bf16: a(cap_tok * max_q8_dim * 2)?,
        d_xn_q8: a(cap_tok * max_q8_dim)?,
        d_xn_ds: a(cap_tok * (max_q8_dim / 16) * 8)?,
        d_attn_f32: a(cap_tok * qd * 4)?,
        d_q_f32: a(cap_tok * nh * 2 * hd * 4)?,
        d_k_f32: a(cap_tok * nkv * hd * 4)?,
        d_v_f32: a(cap_tok * nkv * hd * 4)?,
        d_q_f16: a(cap_tok * qd * 2)?,
        d_gate_f16: a(cap_tok * qd * 2)?,
        d_k_f16: a(cap_tok * nkv * hd * 2)?,
        d_v_f16: a(cap_tok * nkv * hd * 2)?,
        d_gate_f32: a(cap_tok * n_ff * 4)?,
        d_up_f32: a(cap_tok * n_ff * 4)?,
        d_sw_bf16: a(cap_tok * n_ff * 2)?,
        d_sw_q8: a(cap_tok * n_ff)?,
        d_sw_ds: a(cap_tok * (n_ff / 16) * 8)?,
        // F32: the prefill GDN kernels read `qkvz` / `z` as floats.
        d_qkv: a(cap_tok * cd * 4)?,
        d_z: a(cap_tok * vd * 4)?,
        d_qkv_silu: a(cap_tok * cd * 4)?,
        d_ba: a(cap_tok * 2 * nv * 4)?,
        d_gb: a(cap_tok * 2 * nv * 4)?,
        d_delta_out: a(cap_tok * vd * 4)?,
        d_gdn_bf16: a(cap_tok * vd * 2)?,
        d_gdn_q8: a(cap_tok * vd)?,
        d_gdn_ds: a(cap_tok * (vd / 16) * 8)?,
        d_mrope: a(cap_tok * 3 * 4)?,
        d_segs: a(cap_segs * 32)?,
        d_frame: a((4 + cap_tok + 2 * cap_segs) * 4)?,
        d_readout_pos: a(cap_ro * 4)?,
        d_readout_out: a(cap_ro * e * 4)?,
        // Split-K partials for the batch-invariant launches: at most `m * rows * 4 * 16` bytes
        // (`rows <= 2048` -> `128 KiB` per token), capped so long contexts stay bounded.
        d_splitk: a(cap_tok.min(2048) * 128 * 1024)?,
    })
}
