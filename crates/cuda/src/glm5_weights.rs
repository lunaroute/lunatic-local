//! Streaming shard-by-shard HF safetensors loader for GLM-5.3-Flash (`glm5_next`) on CUDA `TP=1|2`.

use crate::glm5_config::{Glm5Config, Glm5LayerKind, Glm5MlpKind};
use crate::qsc_cuda::{QscLinear, QscMoeExperts};
use crate::runtime::{Context as CudaContext, DeviceBuffer, Kernels, Sm, Stream};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use quant::Canonical;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5TpShard {
    pub rank: usize,
    pub world: usize,
}

impl Glm5TpShard {
    pub fn single() -> Self {
        Self { rank: 0, world: 1 }
    }

    pub fn split_range(&self, total: usize) -> (usize, usize) {
        let base = total / self.world;
        let rem = total % self.world;
        let start = self.rank * base + self.rank.min(rem);
        let len = base + usize::from(self.rank < rem);
        (start, len)
    }
}

pub struct Glm5HcGpu {
    pub fn_w: QscLinear,     // [24, 4 * hidden] bf16
    pub base: DeviceBuffer,  // [24] f32
    pub scale: DeviceBuffer, // [3] f32
}

pub struct Glm5KdaGpu {
    pub n_heads_local: usize,
    pub head_dim: usize,
    pub qkv_proj: QscLinear,    // [3 * qkv_local, hidden] bf16/q8_0 (fused q+k+v)
    pub o_proj: QscLinear,      // [hidden, qkv_local] bf16/q8_0
    pub conv_w: DeviceBuffer,   // [3 * qkv_local, 4] f32
    pub f_a_proj: QscLinear,    // [head_dim, hidden] bf16 (replicated)
    pub f_b_proj: QscLinear,    // [qkv_local, head_dim] bf16 (sharded)
    pub dt_bias: DeviceBuffer,  // [qkv_local] f32
    pub a_log: DeviceBuffer,    // [n_heads_local] f32
    pub b_proj: QscLinear,      // [n_heads_local, hidden] bf16
    pub g_a_proj: QscLinear,    // [head_dim, hidden] bf16 (replicated)
    pub g_b_proj: QscLinear,    // [qkv_local, head_dim] bf16 (sharded)
    pub o_norm_w: DeviceBuffer, // [head_dim] f32
}

pub struct Glm5DsaGpu {
    pub n_heads_local: usize,
    pub q_a_proj: QscLinear,         // [q_lora_rank, hidden] bf16
    pub q_a_norm: DeviceBuffer,      // [q_lora_rank] bf16
    pub q_b_proj: QscLinear,         // [n_heads_local * qk_nope, q_lora_rank] bf16
    pub kv_a_proj: QscLinear,        // [kv_lora_rank, hidden] bf16
    pub kv_a_norm: DeviceBuffer,     // [kv_lora_rank] bf16
    pub w_uk: DeviceBuffer,          // [n_heads_local, kv_lora_rank, qk_nope] bf16
    pub w_uv: DeviceBuffer,          // [n_heads_local, v_head_dim, kv_lora_rank] bf16
    pub o_proj: QscLinear,           // [hidden, n_heads_local * v_head_dim] bf16
    pub idx_wq_b: QscLinear,         // [index_n_heads * index_head_dim, q_lora_rank] bf16
    pub idx_wk: QscLinear,           // [index_head_dim, hidden] bf16
    pub idx_k_norm_w: DeviceBuffer,  // [index_head_dim] bf16
    pub idx_k_norm_b: DeviceBuffer,  // [index_head_dim] bf16
    pub idx_weights_proj: QscLinear, // [index_n_heads, hidden] bf16
    pub idx_kpool_gate: QscLinear,   // [index_head_dim, hidden] bf16
    pub idx_kpool_ape: DeviceBuffer, // [4, index_head_dim] f32
}

pub enum Glm5MixerGpu {
    Kda(Glm5KdaGpu),
    Dsa(Glm5DsaGpu),
}

pub struct Glm5DenseFfnGpu {
    pub gate_proj: QscLinear, // [inter_local, hidden] NVFP4 or BF16
    pub up_proj: QscLinear,   // [inter_local, hidden] NVFP4 or BF16
    pub down_proj: QscLinear, // [hidden, inter_local] NVFP4 or BF16
}

pub struct Glm5MoEGpu {
    pub is_nvfp4: bool,
    pub n_experts: usize,
    pub inter_local: usize,
    pub router_w: QscLinear,               // [n_experts, hidden] bf16
    pub router_bias: DeviceBuffer,         // [n_experts] f32
    pub qsc_moe: Option<QscMoeExperts>,    // packed Qsc NVFP4 routed experts (uses Blackwell sm_120a Tensor-Core / LPT / M1 kernels)
    pub gate_codes: DeviceBuffer,          // BF16 fallback [E, inter_local, hidden] bf16
    pub gate_params: Option<DeviceBuffer>,
    pub gate_scales: DeviceBuffer,
    pub up_codes: DeviceBuffer,
    pub up_params: Option<DeviceBuffer>,
    pub up_scales: DeviceBuffer,
    pub down_codes: DeviceBuffer,
    pub down_params: Option<DeviceBuffer>,
    pub down_scales: DeviceBuffer,
    pub shared_gu: QscLinear,   // [2 * shared_inter_local, hidden] bf16/q8_0 (fused gate+up)
    pub shared_down: QscLinear, // [hidden, shared_inter_local] bf16/q8_0
}

pub enum Glm5FfnGpu {
    Dense(Glm5DenseFfnGpu),
    MoE(Glm5MoEGpu),
}

pub struct Glm5LayerGpu {
    pub hc_attn: Glm5HcGpu,
    pub input_layernorm: DeviceBuffer, // [hidden] bf16
    pub mixer: Glm5MixerGpu,
    pub hc_ffn: Glm5HcGpu,
    pub post_attention_layernorm: DeviceBuffer, // [hidden] bf16
    pub ffn: Glm5FfnGpu,
}

pub struct Glm5Weights {
    pub shard: Glm5TpShard,
    pub vocab_start: usize,
    pub vocab_local: usize,
    pub embed_tokens: DeviceBuffer, // [vocab_size, hidden] bf16 (replicated)
    pub final_norm: DeviceBuffer,   // [hidden] bf16
    pub lm_head: QscLinear,         // [vocab_local, hidden] bf16 (vocab-sharded)
    pub layers: Vec<Glm5LayerGpu>,
    pub vram_bytes: usize,
}

fn upload_raw(ctx: &CudaContext, bytes: &[u8], vram: &mut usize) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.len().max(4))?;
    if !bytes.is_empty() {
        b.write(0, bytes)?;
    }
    *vram += b.len();
    Ok(b)
}

fn read_bf16_bytes(st: &Safetensors, name: &str) -> Result<Vec<u8>> {
    let (v, raw) = st.raw(name).with_context(|| format!("missing tensor {name}"))?;
    match v.dtype {
        Dtype::Bf16 => Ok(raw.to_vec()),
        Dtype::F32 => {
            let fs: &[f32] = bytemuck::cast_slice(raw);
            let mut out = Vec::with_capacity(fs.len() * 2);
            for &x in fs {
                out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let hs: &[u16] = bytemuck::cast_slice(raw);
            let mut out = Vec::with_capacity(hs.len() * 2);
            for &bits in hs {
                let x = half::f16::from_bits(bits).to_f32();
                out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("{name}: unsupported dtype {other:?} for bf16 tensor"),
    }
}

fn slice_bf16_2d(
    st: &Safetensors,
    name: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
) -> Result<Vec<u8>> {
    let (v, raw) = st.raw(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(v.shape.len() == 2, "{name}: expected 2D, got {:?}", v.shape);
    let total_rows = v.shape[0];
    let total_cols = v.shape[1];
    ensure!(
        row0 + nrows <= total_rows && col0 + ncols <= total_cols,
        "{name}: slice [{row0}..{}, {col0}..{}] out of bounds {:?}",
        row0 + nrows,
        col0 + ncols,
        v.shape
    );
    let mut out = Vec::with_capacity(nrows * ncols * 2);
    match v.dtype {
        Dtype::Bf16 => {
            for r in row0..row0 + nrows {
                let off = (r * total_cols + col0) * 2;
                out.extend_from_slice(&raw[off..off + ncols * 2]);
            }
        }
        Dtype::F32 => {
            let fs: &[f32] = bytemuck::cast_slice(raw);
            for r in row0..row0 + nrows {
                for c in col0..col0 + ncols {
                    out.extend_from_slice(&bf16::from_f32(fs[r * total_cols + c]).to_le_bytes());
                }
            }
        }
        other => bail!("{name}: unsupported dtype {other:?} for bf16 2D"),
    }
    Ok(out)
}

pub fn glm5_dense_q8_enabled() -> bool {
    matches!(
        std::env::var("LUNATIC_GLM5_DENSE_Q8").ok().as_deref(),
        Some("1" | "true" | "yes" | "q8_0")
    )
}

fn quantize_bf16_to_q8_0_parallel(bf16_bytes: &[u8], nrows: usize, ncols: usize) -> (Vec<u8>, Vec<u8>) {
    let nb32 = ncols / 32;
    let row_code_b = ncols;
    let row_param_b = nb32 * 2;
    let src_row_b = ncols * 2;
    let mut codes = vec![0u8; nrows * row_code_b];
    let mut params = vec![0u8; nrows * row_param_b];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 12)
        .min(nrows.max(1));
    let chunk_rows = nrows.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * chunk_rows;
            if r0 >= nrows {
                break;
            }
            let cnt = (nrows - r0).min(chunk_rows);
            let (cc, c_next) = c_rest.split_at_mut(cnt * row_code_b);
            let (pc, p_next) = p_rest.split_at_mut(cnt * row_param_b);
            c_rest = c_next;
            p_rest = p_next;
            let src_slice = &bf16_bytes[r0 * src_row_b..(r0 + cnt) * src_row_b];
            s.spawn(move || {
                for lr in 0..cnt {
                    let srow = &src_slice[lr * src_row_b..(lr + 1) * src_row_b];
                    let cr = &mut cc[lr * row_code_b..(lr + 1) * row_code_b];
                    let pr = &mut pc[lr * row_param_b..(lr + 1) * row_param_b];
                    for b in 0..nb32 {
                        let mut fbuf = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        let base = b * 64;
                        for j in 0..32 {
                            let v = bf16::from_le_bytes([srow[base + j * 2], srow[base + j * 2 + 1]]).to_f32();
                            fbuf[j] = v;
                            amax = amax.max(v.abs());
                        }
                        let dh = half::f16::from_f32(amax * (1.0 / 127.0));
                        pr[b * 2..b * 2 + 2].copy_from_slice(&dh.to_le_bytes());
                        let d = dh.to_f32();
                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let cb = &mut cr[b * 32..(b + 1) * 32];
                        for j in 0..32 {
                            let q = (fbuf[j] * inv).round().clamp(-127.0, 127.0) as i8;
                            cb[j] = q as u8;
                        }
                    }
                }
            });
        }
    });
    (codes, params)
}

#[allow(clippy::too_many_arguments)]
fn load_fused_bf16_linear(
    ctx: &CudaContext,
    st: &Safetensors,
    names: &[(&str, usize, usize)],
    col0: usize,
    ncols: usize,
    vram: &mut usize,
) -> Result<QscLinear> {
    let total_rows: usize = names.iter().map(|&(_, _, nr)| nr).sum();
    let mut bytes = Vec::with_capacity(total_rows * ncols * 2);
    for &(name, row0, nrows) in names {
        let part = slice_bf16_2d(st, name, row0, nrows, col0, ncols)?;
        bytes.extend_from_slice(&part);
    }
    let q = if glm5_dense_q8_enabled() && (ncols & 31) == 0 {
        let (codes, params) = quantize_bf16_to_q8_0_parallel(&bytes, total_rows, ncols);
        QscLinear::from_host_streams(ctx, Canonical::Q8, &codes, &params, total_rows, ncols, None)?
    } else {
        QscLinear::from_host_streams(ctx, Canonical::Bf16, &bytes, &[], total_rows, ncols, None)?
    };
    *vram += q.codes.len() + q.params.as_ref().map_or(0, |p| p.len());
    Ok(q)
}

#[allow(clippy::too_many_arguments)]
fn load_bf16_linear(
    ctx: &CudaContext,
    st: &Safetensors,
    name: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
    vram: &mut usize,
) -> Result<QscLinear> {
    load_bf16_linear_ex(ctx, st, name, row0, nrows, col0, ncols, true, vram)
}

#[allow(clippy::too_many_arguments)]
fn load_bf16_linear_ex(
    ctx: &CudaContext,
    st: &Safetensors,
    name: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
    allow_q8: bool,
    vram: &mut usize,
) -> Result<QscLinear> {
    let bytes = slice_bf16_2d(st, name, row0, nrows, col0, ncols)?;
    let q = if allow_q8 && glm5_dense_q8_enabled() && (ncols & 31) == 0 {
        let (codes, params) = quantize_bf16_to_q8_0_parallel(&bytes, nrows, ncols);
        QscLinear::from_host_streams(ctx, Canonical::Q8, &codes, &params, nrows, ncols, None)?
    } else {
        QscLinear::from_host_streams(ctx, Canonical::Bf16, &bytes, &[], nrows, ncols, None)?
    };
    *vram += q.codes.len() + q.params.as_ref().map_or(0, |p| p.len());
    Ok(q)
}

fn read_validated_scale_2(st: &Safetensors, prefix: &str) -> Result<f32> {
    let name = format!("{prefix}.weight_scale_2");
    let vals = st
        .read_f32(&name)
        .with_context(|| format!("missing NVFP4 {name}"))?;
    ensure!(!vals.is_empty(), "{name}: empty scale");
    let s = vals[0];
    ensure!(
        s.is_finite() && s > 0.0,
        "invalid weight_scale_2={s} for {prefix} (must be finite and > 0)"
    );
    Ok(s)
}

/// Convert a ModelOpt NVFP4 submatrix `[row0..row0+nrows, col0..col0+ncols]` into `QscLinear`
/// (`Canonical::Nvfp4` split-half nibble layout + per-16-elem FP8 E4M3 scales) and repack for `sm_120a`/`sm_121a`.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_or_bf16_linear(
    ctx: &CudaContext,
    kernels: &Kernels,
    stream: &Stream,
    st: &Safetensors,
    prefix: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
    vram: &mut usize,
) -> Result<QscLinear> {
    let wname = format!("{prefix}.weight");
    let sname = format!("{prefix}.weight_scale");
    if !st.has(&sname) {
        return load_bf16_linear(ctx, st, &wname, row0, nrows, col0, ncols, vram);
    }
    ensure!(
        (col0 & 63) == 0 && (ncols & 63) == 0,
        "{prefix}: NVFP4 col slice [{col0}..{}] must be 64-aligned",
        col0 + ncols
    );
    let scale_2 = read_validated_scale_2(st, prefix)?;
    let (wv, w_raw) = st.raw(&wname)?;
    let (sv, s_raw) = st.raw(&sname)?;
    ensure!(wv.dtype == Dtype::U8, "{wname}: expected U8, got {:?}", wv.dtype);
    ensure!(
        sv.dtype == Dtype::F8E4M3,
        "{sname}: expected F8E4M3, got {:?}",
        sv.dtype
    );
    let total_cols = wv.shape[1] * 2;
    let w_row_len = total_cols / 2;
    let s_row_len = total_cols / 16;
    let blocks_per_row = ncols / 64;
    let n_blocks = nrows * blocks_per_row;
    let mut codes = vec![0u8; n_blocks * 32];
    let mut params = vec![0u8; n_blocks * 4];

    for r in 0..nrows {
        let sr = row0 + r;
        let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
        let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
        for g_out in 0..(ncols / 16) {
            let g_src = (col0 / 16) + g_out;
            let b = r * blocks_per_row + (g_out / 4);
            let gg = g_out % 4;
            params[b * 4 + gg] = s_row[g_src] & 0x7F;
            let pg = &w_row[g_src * 8..g_src * 8 + 8];
            let dst = &mut codes[b * 32 + gg * 8..b * 32 + gg * 8 + 8];
            for j in 0..8 {
                let sh = (j & 1) * 4;
                let e_lo = (pg[j / 2] >> sh) & 0x0F;
                let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
                dst[j] = e_lo | (e_hi << 4);
            }
        }
    }

    let mut q = QscLinear::from_host_streams(
        ctx,
        Canonical::Nvfp4,
        &codes,
        &params,
        nrows,
        ncols,
        Some(scale_2),
    )?;
    let _ = q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
    *vram += q.codes.len() + q.params.as_ref().map_or(0, |p| p.len());
    Ok(q)
}

fn load_hc(
    ctx: &CudaContext,
    st: &Safetensors,
    lp: &str,
    which: &str,
    flat_dim: usize,
    vram: &mut usize,
) -> Result<Glm5HcGpu> {
    // Support both NVIDIA checkpoint naming (`hc_attn_fn`) and transformers naming (`attn_hc.fn`).
    let (fn_name, base_name, scale_name) = if st.has(&format!("{lp}.hc_{which}_fn")) {
        (
            format!("{lp}.hc_{which}_fn"),
            format!("{lp}.hc_{which}_base"),
            format!("{lp}.hc_{which}_scale"),
        )
    } else {
        (
            format!("{lp}.{which}_hc.fn"),
            format!("{lp}.{which}_hc.base"),
            format!("{lp}.{which}_hc.scale"),
        )
    };
    let fn_w = load_bf16_linear_ex(ctx, st, &fn_name, 0, 24, 0, flat_dim, false, vram)?;
    let base_f32 = st.read_f32(&base_name)?;
    let scale_f32 = st.read_f32(&scale_name)?;
    Ok(Glm5HcGpu {
        fn_w,
        base: upload_raw(ctx, bytemuck::cast_slice(&base_f32), vram)?,
        scale: upload_raw(ctx, bytemuck::cast_slice(&scale_f32), vram)?,
    })
}

fn slice_modelopt_nvfp4_qsc(
    st: &Safetensors,
    prefix: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32)> {
    ensure!((col0 & 63) == 0 && (ncols & 63) == 0, "{prefix}: Qsc NVFP4 col slice must be 64-aligned");
    let scale_2 = read_validated_scale_2(st, prefix)?;
    let wname = format!("{prefix}.weight");
    let sname = format!("{prefix}.weight_scale");
    let (wv, w_raw) = st.raw(&wname)?;
    let (sv, s_raw) = st.raw(&sname)?;
    ensure!(wv.dtype == Dtype::U8, "{wname}: expected U8");
    ensure!(sv.dtype == Dtype::F8E4M3, "{sname}: expected F8E4M3");
    let total_cols = wv.shape[1] * 2;
    let w_row_len = total_cols / 2;
    let s_row_len = total_cols / 16;
    let blocks_per_row = ncols / 64;
    let n_blocks = nrows * blocks_per_row;
    let mut codes = vec![0u8; n_blocks * 32];
    let mut params = vec![0u8; n_blocks * 4];
    for r in 0..nrows {
        let sr = row0 + r;
        let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
        let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
        for g_out in 0..(ncols / 16) {
            let g_src = (col0 / 16) + g_out;
            let b = r * blocks_per_row + (g_out / 4);
            let gg = g_out % 4;
            params[b * 4 + gg] = s_row[g_src] & 0x7F;
            let pg = &w_row[g_src * 8..g_src * 8 + 8];
            let dst = &mut codes[b * 32 + gg * 8..b * 32 + gg * 8 + 8];
            for j in 0..8 {
                let sh = (j & 1) * 4;
                let e_lo = (pg[j / 2] >> sh) & 0x0F;
                let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
                dst[j] = e_lo | (e_hi << 4);
            }
        }
    }
    Ok((codes, params, scale_2))
}

fn slice_modelopt_nvfp4_raw(
    st: &Safetensors,
    prefix: &str,
    row0: usize,
    nrows: usize,
    col0: usize,
    ncols: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32)> {
    ensure!((col0 & 15) == 0 && (ncols & 15) == 0, "{prefix}: col slice must be 16-aligned");
    let scale_2 = read_validated_scale_2(st, prefix)?;
    let wname = format!("{prefix}.weight");
    let sname = format!("{prefix}.weight_scale");
    let (wv, w_raw) = st.raw(&wname)?;
    let (sv, s_raw) = st.raw(&sname)?;
    ensure!(wv.dtype == Dtype::U8, "{wname}: expected U8");
    ensure!(sv.dtype == Dtype::F8E4M3, "{sname}: expected F8E4M3");
    let total_cols = wv.shape[1] * 2;
    let w_stride = total_cols / 2;
    let s_stride = total_cols / 16;

    let mut codes = Vec::with_capacity(nrows * (ncols / 2));
    let mut params = Vec::with_capacity(nrows * (ncols / 16));
    for r in row0..row0 + nrows {
        let w_off = r * w_stride + col0 / 2;
        codes.extend_from_slice(&w_raw[w_off..w_off + ncols / 2]);
        let s_off = r * s_stride + col0 / 16;
        params.extend_from_slice(&s_raw[s_off..s_off + ncols / 16]);
    }
    Ok((codes, params, scale_2))
}

impl Glm5Weights {
    pub fn load(
        ctx: &CudaContext,
        kernels: &Kernels,
        dir: &Path,
        cfg: &Glm5Config,
        shard: Glm5TpShard,
        _sm: Sm,
        stream: &Stream,
    ) -> Result<Self> {
        ensure!(
            matches!(shard.world, 1 | 2) && shard.rank < shard.world,
            "Glm5Weights supports TP=1 or TP=2, got rank={} world={}",
            shard.rank,
            shard.world
        );
        ensure!(
            cfg.linear_num_heads % shard.world == 0 && cfg.num_attention_heads % shard.world == 0,
            "attention/KDA heads must be divisible by TP world={}",
            shard.world
        );
        ensure!(
            cfg.intermediate_size % shard.world == 0 && cfg.moe_intermediate_size % shard.world == 0,
            "MLP intermediate sizes must be divisible by TP world={}",
            shard.world
        );

        let st = Safetensors::open_dir(dir)
            .with_context(|| format!("open safetensors in {}", dir.display()))?;
        let base_prefix = if st.has("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let mut vram = 0usize;
        let d = cfg.hidden_size;

        // Replicated embed_tokens & final_norm; vocab-sharded lm_head
        let emb_bytes = read_bf16_bytes(&st, &format!("{base_prefix}.embed_tokens.weight"))?;
        let embed_tokens = upload_raw(ctx, &emb_bytes, &mut vram)?;
        let norm_bytes = read_bf16_bytes(&st, &format!("{base_prefix}.norm.weight"))?;
        let final_norm = upload_raw(ctx, &norm_bytes, &mut vram)?;

        let (vocab_start, vocab_local) = shard.split_range(cfg.vocab_size);
        let lm_head = load_bf16_linear(
            ctx,
            &st,
            "lm_head.weight",
            vocab_start,
            vocab_local,
            0,
            d,
            &mut vram,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let lp = format!("{base_prefix}.layers.{li}");
            let hc_attn = load_hc(ctx, &st, &lp, "attn", 4 * d, &mut vram)?;
            let input_layernorm = upload_raw(
                ctx,
                &read_bf16_bytes(&st, &format!("{lp}.input_layernorm.weight"))?,
                &mut vram,
            )?;

            let mixer = match cfg.layer_types[li] {
                Glm5LayerKind::Kda => {
                    let (h0, nh_loc) = shard.split_range(cfg.linear_num_heads);
                    let hd = cfg.linear_head_dim;
                    let qkv0 = h0 * hd;
                    let qkv_loc = nh_loc * hd;
                    let sp = format!("{lp}.self_attn");

                    let qkv_proj = load_fused_bf16_linear(
                        ctx,
                        &st,
                        &[
                            (&format!("{sp}.q_proj.weight"), qkv0, qkv_loc),
                            (&format!("{sp}.k_proj.weight"), qkv0, qkv_loc),
                            (&format!("{sp}.v_proj.weight"), qkv0, qkv_loc),
                        ],
                        0,
                        d,
                        &mut vram,
                    )?;
                    let o_proj = load_bf16_linear(ctx, &st, &format!("{sp}.o_proj.weight"), 0, d, qkv0, qkv_loc, &mut vram)?;

                    // Conv1d weights: either 3 separate `{q,k,v}_conv1d.weight` or fused `conv1d.weight`
                    let mut conv_f32 = Vec::with_capacity(3 * qkv_loc * 4);
                    if st.has(&format!("{sp}.q_conv1d.weight")) {
                        for nm in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                            let all = st.read_f32(&format!("{sp}.{nm}.weight"))?;
                            conv_f32.extend_from_slice(&all[qkv0 * 4..(qkv0 + qkv_loc) * 4]);
                        }
                    } else {
                        let all = st.read_f32(&format!("{sp}.conv1d.weight"))?;
                        let full_qkv = cfg.linear_num_heads * hd;
                        for part in 0..3 {
                            let base_ch = part * full_qkv + qkv0;
                            conv_f32.extend_from_slice(&all[base_ch * 4..(base_ch + qkv_loc) * 4]);
                        }
                    }
                    let conv_w = upload_raw(ctx, bytemuck::cast_slice(&conv_f32), &mut vram)?;

                    // Forget gate: either `self_attn.f_a_proj` or `self_attn.forget_gate.f_a_proj`
                    let fgp = if st.has(&format!("{sp}.f_a_proj.weight")) {
                        sp.clone()
                    } else {
                        format!("{sp}.forget_gate")
                    };
                    let f_a_proj = load_bf16_linear(ctx, &st, &format!("{fgp}.f_a_proj.weight"), 0, hd, 0, d, &mut vram)?;
                    let f_b_proj = load_bf16_linear(ctx, &st, &format!("{fgp}.f_b_proj.weight"), qkv0, qkv_loc, 0, hd, &mut vram)?;
                    let dt_all = st.read_f32(&format!("{fgp}.dt_bias"))?;
                    let dt_bias = upload_raw(ctx, bytemuck::cast_slice(&dt_all[qkv0..qkv0 + qkv_loc]), &mut vram)?;
                    let alog_all = st.read_f32(&format!("{fgp}.A_log"))?;
                    let a_log = upload_raw(ctx, bytemuck::cast_slice(&alog_all[h0..h0 + nh_loc]), &mut vram)?;
                    let b_proj = load_bf16_linear(ctx, &st, &format!("{sp}.b_proj.weight"), h0, nh_loc, 0, d, &mut vram)?;
                    let g_a_proj = load_bf16_linear(ctx, &st, &format!("{sp}.g_a_proj.weight"), 0, hd, 0, d, &mut vram)?;
                    let g_b_proj = load_bf16_linear(ctx, &st, &format!("{sp}.g_b_proj.weight"), qkv0, qkv_loc, 0, hd, &mut vram)?;
                    let onw = st.read_f32(&format!("{sp}.o_norm.weight"))?;
                    let o_norm_w = upload_raw(ctx, bytemuck::cast_slice(&onw), &mut vram)?;

                    Glm5MixerGpu::Kda(Glm5KdaGpu {
                        n_heads_local: nh_loc,
                        head_dim: hd,
                        qkv_proj,
                        o_proj,
                        conv_w,
                        f_a_proj,
                        f_b_proj,
                        dt_bias,
                        a_log,
                        b_proj,
                        g_a_proj,
                        g_b_proj,
                        o_norm_w,
                    })
                }
                Glm5LayerKind::Dsa => {
                    let (h0, nh_loc) = shard.split_range(cfg.num_attention_heads);
                    let ql = cfg.q_lora_rank;
                    let kvl = cfg.kv_lora_rank;
                    let qk = cfg.qk_nope_head_dim;
                    let vd = cfg.v_head_dim;
                    let sp = format!("{lp}.self_attn");

                    let q_a_proj = load_bf16_linear(ctx, &st, &format!("{sp}.q_a_proj.weight"), 0, ql, 0, d, &mut vram)?;
                    let q_a_norm = upload_raw(ctx, &read_bf16_bytes(&st, &format!("{sp}.q_a_layernorm.weight"))?, &mut vram)?;
                    let q_b_proj = load_bf16_linear(ctx, &st, &format!("{sp}.q_b_proj.weight"), h0 * qk, nh_loc * qk, 0, ql, &mut vram)?;
                    let kv_a_proj = load_bf16_linear(ctx, &st, &format!("{sp}.kv_a_proj_with_mqa.weight"), 0, kvl, 0, d, &mut vram)?;
                    let kv_a_norm = upload_raw(ctx, &read_bf16_bytes(&st, &format!("{sp}.kv_a_layernorm.weight"))?, &mut vram)?;

                    // Pre-split kv_b_proj [nh * (qk + vd), kvl] into:
                    //   w_uk [nh_loc, kvl, qk] (transposed per head for q_abs = q_nope @ W_UK)
                    //   w_uv [nh_loc, vd, kvl] (direct for o_head = o_lat @ W_UV^T)
                    let kvb_slice = slice_bf16_2d(
                        &st,
                        &format!("{sp}.kv_b_proj.weight"),
                        h0 * (qk + vd),
                        nh_loc * (qk + vd),
                        0,
                        kvl,
                    )?;
                    let kvb_u16: &[u16] = bytemuck::cast_slice(&kvb_slice);
                    let mut w_uk_u16 = vec![0u16; nh_loc * kvl * qk];
                    let mut w_uv_u16 = vec![0u16; nh_loc * vd * kvl];
                    for h in 0..nh_loc {
                        let h_base = h * (qk + vd) * kvl;
                        // W_UK_raw is [qk, kvl] -> transpose to [kvl, qk]
                        for q_i in 0..qk {
                            for r in 0..kvl {
                                w_uk_u16[(h * kvl + r) * qk + q_i] = kvb_u16[h_base + q_i * kvl + r];
                            }
                        }
                        // W_UV is [vd, kvl]
                        let v_src = h_base + qk * kvl;
                        w_uv_u16[h * vd * kvl..(h + 1) * vd * kvl]
                            .copy_from_slice(&kvb_u16[v_src..v_src + vd * kvl]);
                    }
                    let w_uk = upload_raw(ctx, bytemuck::cast_slice(&w_uk_u16), &mut vram)?;
                    let w_uv = upload_raw(ctx, bytemuck::cast_slice(&w_uv_u16), &mut vram)?;
                    let o_proj = load_bf16_linear(ctx, &st, &format!("{sp}.o_proj.weight"), 0, d, h0 * vd, nh_loc * vd, &mut vram)?;

                    // Indexer (replicated)
                    let ip = format!("{sp}.indexer");
                    let idx_wq_b = load_bf16_linear(ctx, &st, &format!("{ip}.wq_b.weight"), 0, cfg.index_n_heads * cfg.index_head_dim, 0, ql, &mut vram)?;
                    let idx_wk = load_bf16_linear(ctx, &st, &format!("{ip}.wk.weight"), 0, cfg.index_head_dim, 0, d, &mut vram)?;
                    let idx_k_norm_w = upload_raw(ctx, &read_bf16_bytes(&st, &format!("{ip}.k_norm.weight"))?, &mut vram)?;
                    let idx_k_norm_b = upload_raw(ctx, &read_bf16_bytes(&st, &format!("{ip}.k_norm.bias"))?, &mut vram)?;
                    let wp_name = if st.has(&format!("{ip}.weights_proj.weight")) {
                        format!("{ip}.weights_proj.weight")
                    } else {
                        format!("{ip}.selector.weights_proj.weight")
                    };
                    let idx_weights_proj = load_bf16_linear(ctx, &st, &wp_name, 0, cfg.index_n_heads, 0, d, &mut vram)?;
                    let idx_kpool_gate = load_bf16_linear(ctx, &st, &format!("{ip}.index_kpool_compress_gate"), 0, cfg.index_head_dim, 0, d, &mut vram)?;
                    let ape_f32 = st.read_f32(&format!("{ip}.index_kpool_compress_ape"))?;
                    let idx_kpool_ape = upload_raw(ctx, bytemuck::cast_slice(&ape_f32), &mut vram)?;

                    Glm5MixerGpu::Dsa(Glm5DsaGpu {
                        n_heads_local: nh_loc,
                        q_a_proj,
                        q_a_norm,
                        q_b_proj,
                        kv_a_proj,
                        kv_a_norm,
                        w_uk,
                        w_uv,
                        o_proj,
                        idx_wq_b,
                        idx_wk,
                        idx_k_norm_w,
                        idx_k_norm_b,
                        idx_weights_proj,
                        idx_kpool_gate,
                        idx_kpool_ape,
                    })
                }
            };

            let hc_ffn = load_hc(ctx, &st, &lp, "ffn", 4 * d, &mut vram)?;
            let post_attention_layernorm = upload_raw(
                ctx,
                &read_bf16_bytes(&st, &format!("{lp}.post_attention_layernorm.weight"))?,
                &mut vram,
            )?;

            let ffn = match cfg.mlp_layer_types[li] {
                Glm5MlpKind::Dense => {
                    let (i0, inter_loc) = shard.split_range(cfg.intermediate_size);
                    let gate_proj = load_nvfp4_or_bf16_linear(
                        ctx, kernels, stream, &st, &format!("{lp}.mlp.gate_proj"), i0, inter_loc, 0, d, &mut vram,
                    )?;
                    let up_proj = load_nvfp4_or_bf16_linear(
                        ctx, kernels, stream, &st, &format!("{lp}.mlp.up_proj"), i0, inter_loc, 0, d, &mut vram,
                    )?;
                    let down_proj = load_nvfp4_or_bf16_linear(
                        ctx, kernels, stream, &st, &format!("{lp}.mlp.down_proj"), 0, d, i0, inter_loc, &mut vram,
                    )?;
                    Glm5FfnGpu::Dense(Glm5DenseFfnGpu {
                        gate_proj,
                        up_proj,
                        down_proj,
                    })
                }
                Glm5MlpKind::Sparse => {
                    let n_exp = cfg.n_routed_experts;
                    let (i0, inter_loc) = shard.split_range(cfg.moe_intermediate_size);
                    let router_w = load_bf16_linear_ex(ctx, &st, &format!("{lp}.mlp.gate.weight"), 0, n_exp, 0, d, false, &mut vram)?;
                    let rb = st.read_f32(&format!("{lp}.mlp.gate.e_score_correction_bias"))?;
                    let router_bias = upload_raw(ctx, bytemuck::cast_slice(&rb), &mut vram)?;

                    let shared_inter = cfg.moe_intermediate_size * cfg.n_shared_experts;
                    let (si0, si_loc) = shard.split_range(shared_inter);
                    let shared_gu = load_fused_bf16_linear(
                        ctx,
                        &st,
                        &[
                            (&format!("{lp}.mlp.shared_experts.gate_proj.weight"), si0, si_loc),
                            (&format!("{lp}.mlp.shared_experts.up_proj.weight"), si0, si_loc),
                        ],
                        0,
                        d,
                        &mut vram,
                    )?;
                    let shared_down = load_bf16_linear(ctx, &st, &format!("{lp}.mlp.shared_experts.down_proj.weight"), 0, d, si0, si_loc, &mut vram)?;

                    // Routed experts: detect NVFP4 vs BF16 (per-expert or fused 3D)
                    let e0_gate_scale = format!("{lp}.mlp.experts.0.gate_proj.weight_scale");
                    let is_nvfp4 = st.has(&e0_gate_scale);

                    if is_nvfp4 && (d & 63) == 0 && (inter_loc & 63) == 0 {
                        let g_c_stride = inter_loc * (d / 2);
                        let g_p_stride = inter_loc * (d / 16);
                        let d_c_stride = d * (inter_loc / 2);
                        let d_p_stride = d * (inter_loc / 16);

                        let w13_codes = DeviceBuffer::alloc(ctx, n_exp * 2 * g_c_stride)?;
                        let w13_params = DeviceBuffer::alloc(ctx, n_exp * 2 * g_p_stride)?;
                        let w2_codes = DeviceBuffer::alloc(ctx, n_exp * d_c_stride)?;
                        let w2_params = DeviceBuffer::alloc(ctx, n_exp * d_p_stride)?;
                        vram += w13_codes.len() + w13_params.len() + w2_codes.len() + w2_params.len();

                        let mut w13_c_host = vec![0u8; n_exp * 2 * g_c_stride];
                        let mut w13_p_host = vec![0u8; n_exp * 2 * g_p_stride];
                        let mut w2_c_host = vec![0u8; n_exp * d_c_stride];
                        let mut w2_p_host = vec![0u8; n_exp * d_p_stride];
                        let mut w13_scales = vec![1.0f32; 2 * n_exp];
                        let mut d_scales = vec![1.0f32; n_exp];

                        let n_threads = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(4)
                            .clamp(1, 12)
                            .min(n_exp.max(1));
                        let exp_chunk = n_exp.div_ceil(n_threads);
                        let err_slot: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
                        std::thread::scope(|s| {
                            let mut w13c_r = w13_c_host.as_mut_slice();
                            let mut w13p_r = w13_p_host.as_mut_slice();
                            let mut w2c_r = w2_c_host.as_mut_slice();
                            let mut w2p_r = w2_p_host.as_mut_slice();
                            let (gs_all, us_all) = w13_scales.split_at_mut(n_exp);
                            let mut gs_r = gs_all;
                            let mut us_r = us_all;
                            let mut ds_r = d_scales.as_mut_slice();
                            for t in 0..n_threads {
                                let e0 = t * exp_chunk;
                                if e0 >= n_exp {
                                    break;
                                }
                                let cnt = (n_exp - e0).min(exp_chunk);
                                let (w13c, n1) = w13c_r.split_at_mut(cnt * 2 * g_c_stride); w13c_r = n1;
                                let (w13p, n2) = w13p_r.split_at_mut(cnt * 2 * g_p_stride); w13p_r = n2;
                                let (w2c, n3) = w2c_r.split_at_mut(cnt * d_c_stride); w2c_r = n3;
                                let (w2p, n4) = w2p_r.split_at_mut(cnt * d_p_stride); w2p_r = n4;
                                let (gs, n5) = gs_r.split_at_mut(cnt); gs_r = n5;
                                let (us, n6) = us_r.split_at_mut(cnt); us_r = n6;
                                let (ds, n7) = ds_r.split_at_mut(cnt); ds_r = n7;
                                let st_ref = &st;
                                let lp_ref = &lp;
                                let err_ref = &err_slot;
                                s.spawn(move || {
                                    for le in 0..cnt {
                                        let e = e0 + le;
                                        let ep = format!("{lp_ref}.mlp.experts.{e}");
                                        let r: Result<()> = (|| {
                                            let (gc, gp, gsc) = slice_modelopt_nvfp4_qsc(st_ref, &format!("{ep}.gate_proj"), i0, inter_loc, 0, d)?;
                                            w13c[(2 * le) * g_c_stride..(2 * le + 1) * g_c_stride].copy_from_slice(&gc);
                                            w13p[(2 * le) * g_p_stride..(2 * le + 1) * g_p_stride].copy_from_slice(&gp);
                                            gs[le] = gsc;

                                            let (uc, up, usc) = slice_modelopt_nvfp4_qsc(st_ref, &format!("{ep}.up_proj"), i0, inter_loc, 0, d)?;
                                            w13c[(2 * le + 1) * g_c_stride..(2 * le + 2) * g_c_stride].copy_from_slice(&uc);
                                            w13p[(2 * le + 1) * g_p_stride..(2 * le + 2) * g_p_stride].copy_from_slice(&up);
                                            us[le] = usc;

                                            let (dc, dp, dsc) = slice_modelopt_nvfp4_qsc(st_ref, &format!("{ep}.down_proj"), 0, d, i0, inter_loc)?;
                                            w2c[le * d_c_stride..(le + 1) * d_c_stride].copy_from_slice(&dc);
                                            w2p[le * d_p_stride..(le + 1) * d_p_stride].copy_from_slice(&dp);
                                            ds[le] = dsc;
                                            Ok(())
                                        })();
                                        if let Err(err) = r {
                                            let mut g = err_ref.lock().unwrap();
                                            if g.is_none() {
                                                *g = Some(err);
                                            }
                                            return;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(err) = err_slot.into_inner().unwrap() {
                            return Err(err);
                        }
                        w13_codes.write(0, &w13_c_host)?;
                        w13_params.write(0, &w13_p_host)?;
                        w2_codes.write(0, &w2_c_host)?;
                        w2_params.write(0, &w2_p_host)?;

                        let w13_exp_scale = upload_raw(ctx, bytemuck::cast_slice(&w13_scales), &mut vram)?;
                        let w2_exp_scale = upload_raw(ctx, bytemuck::cast_slice(&d_scales), &mut vram)?;
                        let nvfp4_fmt = sidecar::canonical_id(Canonical::Nvfp4) as i32;
                        let qsc_moe = QscMoeExperts {
                            w13_codes,
                            w13_params: Some(w13_params),
                            w13_exp_scale: Some(w13_exp_scale),
                            w13_canonical: Canonical::Nvfp4,
                            w13_fmt: nvfp4_fmt,
                            w3_codes: None,
                            w3_params: None,
                            w3_canonical: None,
                            w3_fmt: 0,
                            w2_codes,
                            w2_params: Some(w2_params),
                            w2_exp_scale: Some(w2_exp_scale),
                            w2_canonical: Canonical::Nvfp4,
                            w2_fmt: nvfp4_fmt,
                            n_experts: n_exp,
                            inter: inter_loc,
                            hidden: d,
                        };

                        Glm5FfnGpu::MoE(Glm5MoEGpu {
                            is_nvfp4: true,
                            n_experts: n_exp,
                            inter_local: inter_loc,
                            router_w,
                            router_bias,
                            qsc_moe: Some(qsc_moe),
                            gate_codes: DeviceBuffer::alloc(ctx, 4)?,
                            gate_params: None,
                            gate_scales: DeviceBuffer::alloc(ctx, 4)?,
                            up_codes: DeviceBuffer::alloc(ctx, 4)?,
                            up_params: None,
                            up_scales: DeviceBuffer::alloc(ctx, 4)?,
                            down_codes: DeviceBuffer::alloc(ctx, 4)?,
                            down_params: None,
                            down_scales: DeviceBuffer::alloc(ctx, 4)?,
                            shared_gu,
                            shared_down,
                        })
                    } else if is_nvfp4 {
                        let g_c_stride = inter_loc * (d / 2);
                        let g_p_stride = inter_loc * (d / 16);
                        let d_c_stride = d * (inter_loc / 2);
                        let d_p_stride = d * (inter_loc / 16);

                        let gate_codes = DeviceBuffer::alloc(ctx, n_exp * g_c_stride)?;
                        let gate_params = DeviceBuffer::alloc(ctx, n_exp * g_p_stride)?;
                        let up_codes = DeviceBuffer::alloc(ctx, n_exp * g_c_stride)?;
                        let up_params = DeviceBuffer::alloc(ctx, n_exp * g_p_stride)?;
                        let down_codes = DeviceBuffer::alloc(ctx, n_exp * d_c_stride)?;
                        let down_params = DeviceBuffer::alloc(ctx, n_exp * d_p_stride)?;
                        vram += gate_codes.len()
                            + gate_params.len()
                            + up_codes.len()
                            + up_params.len()
                            + down_codes.len()
                            + down_params.len();

                        let mut g_scales = vec![1.0f32; n_exp];
                        let mut u_scales = vec![1.0f32; n_exp];
                        let mut d_scales = vec![1.0f32; n_exp];

                        for e in 0..n_exp {
                            let ep = format!("{lp}.mlp.experts.{e}");
                            let (gc, gp, gs) = slice_modelopt_nvfp4_raw(&st, &format!("{ep}.gate_proj"), i0, inter_loc, 0, d)?;
                            gate_codes.write(e * g_c_stride, &gc)?;
                            gate_params.write(e * g_p_stride, &gp)?;
                            g_scales[e] = gs;

                            let (uc, up, us) = slice_modelopt_nvfp4_raw(&st, &format!("{ep}.up_proj"), i0, inter_loc, 0, d)?;
                            up_codes.write(e * g_c_stride, &uc)?;
                            up_params.write(e * g_p_stride, &up)?;
                            u_scales[e] = us;

                            let (dc, dp, ds) = slice_modelopt_nvfp4_raw(&st, &format!("{ep}.down_proj"), 0, d, i0, inter_loc)?;
                            down_codes.write(e * d_c_stride, &dc)?;
                            down_params.write(e * d_p_stride, &dp)?;
                            d_scales[e] = ds;
                        }

                        let gate_scales = upload_raw(ctx, bytemuck::cast_slice(&g_scales), &mut vram)?;
                        let up_scales = upload_raw(ctx, bytemuck::cast_slice(&u_scales), &mut vram)?;
                        let down_scales = upload_raw(ctx, bytemuck::cast_slice(&d_scales), &mut vram)?;

                        Glm5FfnGpu::MoE(Glm5MoEGpu {
                            is_nvfp4: true,
                            n_experts: n_exp,
                            inter_local: inter_loc,
                            router_w,
                            router_bias,
                            qsc_moe: None,
                            gate_codes,
                            gate_params: Some(gate_params),
                            gate_scales,
                            up_codes,
                            up_params: Some(up_params),
                            up_scales,
                            down_codes,
                            down_params: Some(down_params),
                            down_scales,
                            shared_gu,
                            shared_down,
                        })
                    } else {
                        // BF16 routed experts (per-expert or fused 3D `experts.gate_up_proj` + `experts.down_proj`)
                        let g_stride = inter_loc * d * 2;
                        let d_stride = d * inter_loc * 2;
                        let gate_codes = DeviceBuffer::alloc(ctx, n_exp * g_stride)?;
                        let up_codes = DeviceBuffer::alloc(ctx, n_exp * g_stride)?;
                        let down_codes = DeviceBuffer::alloc(ctx, n_exp * d_stride)?;
                        vram += gate_codes.len() + up_codes.len() + down_codes.len();

                        if st.has(&format!("{lp}.mlp.experts.0.gate_proj.weight")) {
                            for e in 0..n_exp {
                                let ep = format!("{lp}.mlp.experts.{e}");
                                let gb = slice_bf16_2d(&st, &format!("{ep}.gate_proj.weight"), i0, inter_loc, 0, d)?;
                                let ub = slice_bf16_2d(&st, &format!("{ep}.up_proj.weight"), i0, inter_loc, 0, d)?;
                                let db = slice_bf16_2d(&st, &format!("{ep}.down_proj.weight"), 0, d, i0, inter_loc)?;
                                gate_codes.write(e * g_stride, &gb)?;
                                up_codes.write(e * g_stride, &ub)?;
                                down_codes.write(e * d_stride, &db)?;
                            }
                        } else {
                            // Fused 3D `experts.gate_up_proj [E, 2*inter, d]` and `experts.down_proj [E, d, inter]`
                            let gu_bytes = read_bf16_bytes(&st, &format!("{lp}.mlp.experts.gate_up_proj"))?;
                            let dn_bytes = read_bf16_bytes(&st, &format!("{lp}.mlp.experts.down_proj"))?;
                            let full_i = cfg.moe_intermediate_size;
                            for e in 0..n_exp {
                                let gu_e = e * 2 * full_i * d * 2;
                                let g_off = gu_e + i0 * d * 2;
                                let u_off = gu_e + (full_i + i0) * d * 2;
                                gate_codes.write(e * g_stride, &gu_bytes[g_off..g_off + g_stride])?;
                                up_codes.write(e * g_stride, &gu_bytes[u_off..u_off + g_stride])?;
                                let mut db = Vec::with_capacity(d_stride);
                                let dn_e = e * d * full_i * 2;
                                for r in 0..d {
                                    let off = dn_e + (r * full_i + i0) * 2;
                                    db.extend_from_slice(&dn_bytes[off..off + inter_loc * 2]);
                                }
                                down_codes.write(e * d_stride, &db)?;
                            }
                        }
                        let ones = vec![1.0f32; n_exp];
                        let gate_scales = upload_raw(ctx, bytemuck::cast_slice(&ones), &mut vram)?;
                        let up_scales = upload_raw(ctx, bytemuck::cast_slice(&ones), &mut vram)?;
                        let down_scales = upload_raw(ctx, bytemuck::cast_slice(&ones), &mut vram)?;

                        Glm5FfnGpu::MoE(Glm5MoEGpu {
                            is_nvfp4: false,
                            n_experts: n_exp,
                            inter_local: inter_loc,
                            router_w,
                            router_bias,
                            qsc_moe: None,
                            gate_codes,
                            gate_params: None,
                            gate_scales,
                            up_codes,
                            up_params: None,
                            up_scales,
                            down_codes,
                            down_params: None,
                            down_scales,
                            shared_gu,
                            shared_down,
                        })
                    }
                }
            };

            layers.push(Glm5LayerGpu {
                hc_attn,
                input_layernorm,
                mixer,
                hc_ffn,
                post_attention_layernorm,
                ffn,
            });

            // Drop clean page cache periodically to keep 121 GiB DGX Spark UMA headroom flat
            if (li + 1) % 4 == 0 {
                st.advise_dontneed_except(&[]);
            }
        }
        st.advise_dontneed_except(&[]);
        stream.synchronize()?;

        Ok(Self {
            shard,
            vocab_start,
            vocab_local,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            vram_bytes: vram,
        })
    }
}
