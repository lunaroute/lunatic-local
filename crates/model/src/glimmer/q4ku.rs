//! Apple10+ NAX INT8 (`int8 x int8 -> int32`) uniform `Q4_K` (`q4ku`) projection kernels for Glimmer.
//!
//! Repacks uniform 256-element `Q4_K` blocks into a 64-row tiled layout (`132 B` / 256 weights vs `144 B` raw,
//! `-8.3%` GPU memory) verified block-by-block on GPU, with lossless fallback to standard `Q4_K` if any block
//! is non-uniform.

use anyhow::{ensure, Context, Result};
use vk::{Buf, Gpu, Item, Pipe};

const Q4KU_MSL: &str = include_str!("q4ku.metal");

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Epilogue {
    None,
    HeadSoftcap { scale: f32, cap: f32 },
    SwiGluInPlace,
}

impl Epilogue {
    fn id(self) -> u32 {
        match self {
            Self::None => 0,
            Self::HeadSoftcap { .. } => 1,
            Self::SwiGluInPlace => 2,
        }
    }
    fn scale_cap(self) -> (u32, u32) {
        match self {
            Self::HeadSoftcap { scale, cap } => (scale.to_bits(), cap.to_bits()),
            _ => (0, 0),
        }
    }
}

pub(super) fn q4ku_enabled(gpu: &Gpu) -> bool {
    gpu.has_metal4()
        && gpu.has_nax()
        && !matches!(
            std::env::var("LUNATIC_GLIMMER_Q4KU").ok().as_deref(),
            Some("0" | "false" | "off")
        )
}

pub(super) fn q4ku_bytes(k: u32, m: u32) -> u64 {
    debug_assert!(k % 256 == 0 && m % 64 == 0);
    let nibbles = (u64::from(m) * u64::from(k)) / 2;
    let meta = (u64::from(m) * u64::from(k / 256)) * 4;
    nibbles + meta
}

fn q4ku_pipe_ex(
    gpu: &Gpu,
    op: u32,
    ep: u32,
    frags: u32,
    splits: u32,
    split_qkv: bool,
    lx: u32,
    bufs: &[&Buf],
) -> Result<Pipe> {
    let sq = u32::from(split_qkv);
    let src = format!(
        "#define Q4KU_OP {op}\n#define Q4KU_EP {ep}\n#define Q4KU_FRAGS {frags}\n#define Q4KU_SPLITS {splits}\n#define Q4KU_SPLIT_QKV {sq}\n{Q4KU_MSL}"
    );
    gpu.native_pipe(&src, bufs, 32, lx)
}

fn q4ku_pipe(gpu: &Gpu, op: u32, ep: u32, frags: u32, splits: u32, lx: u32, bufs: &[&Buf]) -> Result<Pipe> {
    q4ku_pipe_ex(gpu, op, ep, frags, splits, false, lx, bufs)
}

pub(super) fn bind_quant_act(gpu: &Gpu, x: &Buf, codes: &Buf, scales: &Buf, frame: &Buf) -> Result<Pipe> {
    q4ku_pipe(gpu, 1, 0, 1, 1, 32, &[x, codes, scales, frame])
}

pub(super) fn use_unsplit_decode(k: u32, m: u32) -> bool {
    m >= 8192 && k <= 8192
}

pub(super) fn bind_matmul_prefill_only(
    gpu: &Gpu,
    w: &Buf,
    codes: &Buf,
    scales: &Buf,
    out: &Buf,
    aux: &Buf,
    frame: &Buf,
    ep: Epilogue,
) -> Result<Pipe> {
    let e = ep.id();
    let bufs = [w, codes, scales, out, aux, frame];
    q4ku_pipe(gpu, 3, e, 2, 1, 128, &bufs)
}

pub(super) fn matmul_prefill_pipe_item<'a>(
    pipe: &'a Pipe,
    params: &'a [u32; 8],
    n: u32,
    m: u32,
    barrier: bool,
) -> Item<'a> {
    Item::Dispatch2(pipe, bytemuck::cast_slice(params), m.div_ceil(64), n.div_ceil(32), barrier)
}

pub(super) fn bind_matmul(
    gpu: &Gpu,
    w: &Buf,
    codes: &Buf,
    scales: &Buf,
    out: &Buf,
    aux: &Buf,
    frame: &Buf,
    k: u32,
    m: u32,
    ep: Epilogue,
) -> Result<[Pipe; 3]> {
    let e = ep.id();
    let bufs = [w, codes, scales, out, aux, frame];
    let (splits, lx) = if use_unsplit_decode(k, m) { (1, 64) } else { (8, 256) };
    Ok([
        q4ku_pipe(gpu, 2, e, 1, splits, lx, &bufs)?,
        q4ku_pipe(gpu, 2, e, 2, splits, lx, &bufs)?,
        q4ku_pipe(gpu, 3, e, 2, 1, 128, &bufs)?,
    ])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_matmul_qkvg(
    gpu: &Gpu,
    w: &Buf,
    codes: &Buf,
    scales: &Buf,
    out_q: &Buf,
    out_k: &Buf,
    out_v: &Buf,
    out_gate: &Buf,
    frame: &Buf,
    k: u32,
    total_m: u32,
) -> Result<[Pipe; 3]> {
    let bufs = [w, codes, scales, out_q, out_k, out_v, out_gate, frame];
    let (splits, lx) = if use_unsplit_decode(k, total_m) { (1, 64) } else { (8, 256) };
    Ok([
        q4ku_pipe_ex(gpu, 2, 0, 1, splits, true, lx, &bufs)?,
        q4ku_pipe_ex(gpu, 2, 0, 2, splits, true, lx, &bufs)?,
        q4ku_pipe_ex(gpu, 3, 0, 2, 1, true, 128, &bufs)?,
    ])
}

pub(super) fn qkvg_params(k: u32, qd: u32, kd: u32, storage_rows: u32) -> [u32; 8] {
    debug_assert!(
        qd > 0 && kd > 0 && qd.is_multiple_of(64) && kd.is_multiple_of(64) && qd <= 0xFFFF && kd <= 0xFFFF
    );
    let total_m = 2 * qd + 2 * kd;
    let m_src = (kd << 16) | (qd & 0xFFFF);
    [k, total_m, 0, 0, storage_rows, m_src, 0, 0]
}

pub(super) fn bind_copy_row(gpu: &Gpu, src: &Buf, dst: &Buf) -> Result<Pipe> {
    q4ku_pipe(gpu, 4, 0, 1, 1, 32, &[src, dst])
}

pub(super) fn bind_bf16_matmul(
    gpu: &Gpu,
    w: &Buf,
    x: &Buf,
    out: &Buf,
    frame: &Buf,
) -> Result<[Pipe; 2]> {
    let bufs = [w, x, out, frame];
    Ok([
        q4ku_pipe(gpu, 5, 0, 1, 8, 256, &bufs)?,
        q4ku_pipe(gpu, 5, 0, 2, 8, 256, &bufs)?,
    ])
}

pub(super) fn bf16_matmul_item<'a>(
    pipe16: &'a Pipe,
    pipe32: &'a Pipe,
    params: &'a [u32; 8],
    n_rows: u32,
    m: u32,
    barrier: bool,
) -> Item<'a> {
    assert!(
        m.is_multiple_of(32) && params[0].is_multiple_of(32),
        "bf16_matmul_item requires 32-aligned M ({m}) and K ({})",
        params[0]
    );
    let gx = m / 32;
    if n_rows <= 16 {
        Item::Dispatch2(pipe16, bytemuck::cast_slice(params), gx, n_rows.div_ceil(16), barrier)
    } else {
        Item::Dispatch2(pipe32, bytemuck::cast_slice(params), gx, n_rows.div_ceil(32), barrier)
    }
}

/// Repack a raw `Q4_K` byte slice (`[m, k]`) into a single GPU-resident tiled `q4ku` buffer.
/// Returns `Ok(None)` if any 256-element block is non-uniform (caller falls back to raw `Q4_K`).
pub(super) fn try_repack_slice(
    gpu: &Gpu,
    raw: &[u8],
    k: u32,
    m: u32,
    stage: Option<&Buf>,
) -> Result<Option<Buf>> {
    if k == 0 || k % 256 != 0 || m == 0 || m % 64 != 0 {
        return Ok(None);
    }
    let row_bytes = (k as usize / 256) * 144;
    ensure!(raw.len() == (m as usize) * row_bytes, "q4ku raw size mismatch");

    // Fast CPU probe on 4 blocks before allocating GPU buffers.
    let nb_total = (m as usize) * (k as usize / 256);
    for &bi in &[0usize, 1, nb_total / 2, nb_total.saturating_sub(1)] {
        if bi < nb_total && !block_is_uniform(&raw[bi * 144..(bi + 1) * 144]) {
            return Ok(None);
        }
    }

    let owned_stage;
    let stage_buf = match stage {
        Some(b) if b.size as usize >= 64 * row_bytes => b,
        _ => {
            let rows = (((128usize << 20) / row_bytes) & !63usize).max(64).min(m as usize);
            owned_stage = gpu.alloc((rows * row_bytes) as u64)?;
            &owned_stage
        }
    };
    let max_stripe_rows = (((stage_buf.size as usize) / row_bytes) & !63usize)
        .max(64)
        .min(m as usize);
    let dst = gpu.alloc(q4ku_bytes(k, m))?;
    let flag = gpu.alloc(4)?;
    gpu.write_buf(&flag, &[0u8; 4])?;

    let repack_pipe = q4ku_pipe(gpu, 0, 0, 1, 1, 32, &[stage_buf, &dst, &flag])?;
    let nb = k / 256;
    let mut row_off = 0usize;
    while row_off < m as usize {
        let take = (m as usize - row_off).min(max_stripe_rows);
        let slice = &raw[row_off * row_bytes..(row_off + take) * row_bytes];
        gpu.write_buf(stage_buf, slice)?;
        let params: [u32; 8] = [k, m, row_off as u32, take as u32, 0, 0, 0, 0];
        let item = Item::Dispatch2(
            &repack_pipe,
            bytemuck::cast_slice(&params),
            nb.div_ceil(32),
            take as u32,
            true,
        );
        gpu.run_items(&[item], 1)?;
        row_off += take;
    }
    let mut non_u = [0u32; 1];
    gpu.read_buf(&flag, bytemuck::cast_slice_mut(&mut non_u))?;
    if non_u[0] != 0 {
        return Ok(None);
    }
    Ok(Some(dst))
}

/// Repack multiple row-contiguous `Q4_K` slices (`[m_i, k]`) into a single concatenated `q4ku` GPU
/// buffer (`[sum(m_i), k]`) with zero host-side concatenation copy.
pub(super) fn try_repack_concat(
    gpu: &Gpu,
    slices: &[(&[u8], u32)],
    k: u32,
    stage: Option<&Buf>,
) -> Result<Option<Buf>> {
    if k == 0 || k % 256 != 0 || slices.is_empty() || slices.iter().any(|&(_, m)| m == 0 || m % 64 != 0) {
        return Ok(None);
    }
    let row_bytes = (k as usize / 256) * 144;
    let mut total_m = 0u32;
    for &(raw, m) in slices {
        ensure!(raw.len() == (m as usize) * row_bytes, "q4ku concat raw size mismatch");
        let nb_total = (m as usize) * (k as usize / 256);
        for &bi in &[0usize, 1, nb_total / 2, nb_total.saturating_sub(1)] {
            if bi < nb_total && !block_is_uniform(&raw[bi * 144..(bi + 1) * 144]) {
                return Ok(None);
            }
        }
        total_m = total_m.checked_add(m).context("q4ku concat m overflow")?;
    }
    let owned_stage;
    let stage_buf = match stage {
        Some(b) if b.size as usize >= 64 * row_bytes => b,
        _ => {
            let rows = (((128usize << 20) / row_bytes) & !63usize).max(64).min(total_m as usize);
            owned_stage = gpu.alloc((rows * row_bytes) as u64)?;
            &owned_stage
        }
    };
    let max_stripe_rows = (((stage_buf.size as usize) / row_bytes) & !63usize)
        .max(64)
        .min(total_m as usize);
    let dst = gpu.alloc(q4ku_bytes(k, total_m))?;
    let flag = gpu.alloc(4)?;
    gpu.write_buf(&flag, &[0u8; 4])?;

    let repack_pipe = q4ku_pipe(gpu, 0, 0, 1, 1, 32, &[stage_buf, &dst, &flag])?;
    let nb = k / 256;
    let mut dst_row = 0usize;
    for &(raw, m) in slices {
        let mut local_off = 0usize;
        while local_off < m as usize {
            let take = (m as usize - local_off).min(max_stripe_rows);
            let slice = &raw[local_off * row_bytes..(local_off + take) * row_bytes];
            gpu.write_buf(stage_buf, slice)?;
            let params: [u32; 8] = [k, total_m, (dst_row + local_off) as u32, take as u32, 0, 0, 0, 0];
            let item = Item::Dispatch2(
                &repack_pipe,
                bytemuck::cast_slice(&params),
                nb.div_ceil(32),
                take as u32,
                true,
            );
            gpu.run_items(&[item], 1)?;
            local_off += take;
        }
        dst_row += m as usize;
    }
    let mut non_u = [0u32; 1];
    gpu.read_buf(&flag, bytemuck::cast_slice_mut(&mut non_u))?;
    if non_u[0] != 0 {
        return Ok(None);
    }
    Ok(Some(dst))
}

pub(super) fn quant_act_params(k: u32, x_off: u32, n_fixed: u32, storage_rows: u32) -> [u32; 8] {
    [k, 0, x_off, n_fixed, storage_rows, 0, 0, 0]
}

pub(super) fn quant_act_seg_params(k: u32, n_segs: u32, storage_rows: u32) -> [u32; 8] {
    [k, 0, 0, n_segs, storage_rows, 1, 0, 0]
}

pub(super) fn quant_act_item<'a>(
    pipe: &'a Pipe,
    params: &'a [u32; 8],
    k: u32,
    n_rows: u32,
    barrier: bool,
) -> Item<'a> {
    Item::Dispatch2(pipe, bytemuck::cast_slice(params), k / 64, n_rows, barrier)
}

pub(super) fn matmul_params(
    k: u32,
    m: u32,
    x_off: u32,
    n_fixed: u32,
    storage_rows: u32,
    ep: Epilogue,
) -> [u32; 8] {
    let (sc, cp) = ep.scale_cap();
    [k, m, x_off, n_fixed, storage_rows, 0, sc, cp]
}

#[cfg(target_os = "macos")]
pub(super) fn matmul_params_sliced(
    k_weight: u32,
    m_weight: u32,
    k_act: u32,
    m_out: u32,
    storage_rows: u32,
    ep: Epilogue,
) -> [u32; 8] {
    debug_assert!(
        k_act.is_multiple_of(64)
            && k_act <= k_weight
            && m_out <= m_weight
            && m_out <= 0xFFFF
            && (k_act / 64) <= 0xFFFF
    );
    let (sc, cp) = ep.scale_cap();
    let m_src = ((k_act / 64) << 16) | (m_out & 0xFFFF);
    [k_weight, m_weight, 0, 0, storage_rows, m_src, sc, cp]
}

#[cfg(target_os = "macos")]
pub(super) fn matmul_item_prefill<'a>(
    pipes: &'a [Pipe; 3],
    params: &'a [u32; 8],
    n_rows: u32,
    m_out: u32,
    barrier: bool,
) -> Item<'a> {
    Item::Dispatch2(
        &pipes[2],
        bytemuck::cast_slice(params),
        m_out / 64,
        n_rows.div_ceil(64),
        barrier,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_fused_ffn_gate_up_quant(
    gpu: &Gpu,
    w_gate: &Buf,
    w_up: &Buf,
    in_codes: &Buf,
    in_scales: &Buf,
    out_codes: &Buf,
    out_scales: &Buf,
    frame: &Buf,
) -> Result<[Pipe; 2]> {
    let bufs = [w_gate, w_up, in_codes, in_scales, out_codes, out_scales, frame];
    Ok([
        q4ku_pipe(gpu, 6, 0, 2, 1, 128, &bufs)?,
        q4ku_pipe(gpu, 7, 0, 2, 1, 256, &bufs)?,
    ])
}

pub(super) fn fused_ffn_params(
    k: u32,
    m_weight: u32,
    m_out: u32,
    storage_rows: u32,
) -> [u32; 8] {
    debug_assert!(m_out.is_multiple_of(64) && m_out <= m_weight && (m_out == m_weight || m_out <= 0xFFFF));
    let m_src = if m_out == m_weight { 0 } else { m_out & 0xFFFF };
    [k, m_weight, 0, 0, storage_rows, m_src, 0, 0]
}

pub(super) fn fused_ffn_item<'a>(
    pipe_dec: &'a Pipe,
    pipe_prefill: &'a Pipe,
    params: &'a [u32; 8],
    n_rows: u32,
    m_out: u32,
    barrier: bool,
) -> Item<'a> {
    if n_rows <= 32 {
        Item::Dispatch2(
            pipe_dec,
            bytemuck::cast_slice(params),
            m_out / 64,
            n_rows.div_ceil(32),
            barrier,
        )
    } else {
        Item::Dispatch2(
            pipe_prefill,
            bytemuck::cast_slice(params),
            m_out / 64,
            n_rows.div_ceil(64),
            barrier,
        )
    }
}

pub(super) fn matmul_item<'a>(
    pipes: &'a [Pipe; 3],
    params: &'a [u32; 8],
    n_rows: u32,
    k: u32,
    m: u32,
    force_op2: bool,
    barrier: bool,
) -> Item<'a> {
    // `params[5]` encoding contract:
    // - `0`: standard full `m` output (`matmul_params`).
    // - `params[5] >> 16 != 0`: either sliced `k_act` (`matmul_params_sliced`, `m_out` passed separately)
    //   or fused QKV+Gate `(kd << 16) | qd` (`qkvg_params`, where `kd >= 64` guarantees high bits != 0).
    let gx_dec = if use_unsplit_decode(k, m) { m / 64 } else { m / 32 };
    if n_rows <= 16 {
        Item::Dispatch2(&pipes[0], bytemuck::cast_slice(params), gx_dec, n_rows.div_ceil(16), barrier)
    } else if n_rows <= 32 || force_op2 {
        Item::Dispatch2(&pipes[1], bytemuck::cast_slice(params), gx_dec, n_rows.div_ceil(32), barrier)
    } else {
        Item::Dispatch2(&pipes[2], bytemuck::cast_slice(params), m / 64, n_rows.div_ceil(64), barrier)
    }
}

pub(super) fn target_looks_q4ku(g: &gguf::Gguf) -> bool {
    let Some(t) = g
        .tensors
        .iter()
        .find(|t| t.dims.len() >= 2 && t.name.starts_with("blk.") && t.name.ends_with(".weight"))
    else {
        return false;
    };
    if t.ty_raw != 12 {
        return false;
    }
    let Ok(bytes) = g.tensor_bytes(&t.name) else {
        return false;
    };
    bytes.len() >= 144 && block_is_uniform(&bytes[..144])
}

pub(super) fn copy_row_params(k: u32, m_dst: u32, m_src: u32, src_row: u32, dst_row: u32) -> [u32; 8] {
    [k, m_dst, src_row, dst_row, 0, m_src, 0, 0]
}

pub(super) fn copy_row_item<'a>(
    pipe: &'a Pipe,
    params: &'a [u32; 8],
    k: u32,
    barrier: bool,
) -> Item<'a> {
    Item::Dispatch2(pipe, bytemuck::cast_slice(params), (k / 256).div_ceil(32), 1, barrier)
}

pub(super) fn block_is_uniform(blk: &[u8]) -> bool {
    let sc0 = blk[4] & 63;
    let mn0 = blk[8] & 63;
    for j in 1..4 {
        if (blk[4 + j] & 63) != sc0 || (blk[8 + j] & 63) != mn0 {
            return false;
        }
    }
    for j in 4..8 {
        let s = (blk[8 + j] & 15) | ((blk[j] >> 6) << 4);
        let m = (blk[8 + j] >> 4) | ((blk[4 + j] >> 6) << 4);
        if s != sc0 || m != mn0 {
            return false;
        }
    }
    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    if (d.is_finite() && !half::f16::from_f32(d * sc0 as f32).is_finite())
        || (dmin.is_finite() && !half::f16::from_f32(-dmin * mn0 as f32).is_finite())
    {
        return false;
    }
    true
}
