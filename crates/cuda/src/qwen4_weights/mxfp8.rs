//! Convert HF FP8 expert shards directly into the final MXFP8 GPU layout.
use super::*;
use crate::params::Q4PackMxfp8Args;

#[cfg(test)]
mod tests;

#[cfg(target_os = "linux")]
fn advise_dontneed_mmap_slice(slice: &[u8]) {
    let page = 4096usize;
    let beg = (slice.as_ptr() as usize).next_multiple_of(page);
    let end = (slice.as_ptr() as usize + slice.len()) & !(page - 1);
    if end > beg {
        unsafe {
            libc::madvise(beg as *mut libc::c_void, end - beg, libc::MADV_DONTNEED);
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn advise_dontneed_mmap_slice(_slice: &[u8]) {}

// Materialize just the small inverse-scale grid. Accept tensor/per-expert
// scalars and both fused and split 128x128 grids. Gate and up may share a
// block when a fused tensor's half-height is not a multiple of 128.
fn append_scales(
    dst: &mut Vec<u8>,
    st: &Safetensors,
    name: &str,
    expert: usize,
    fused_count: Option<usize>,
    projection: usize,
    rows: usize,
    cols: usize,
) -> Result<usize> {
    let shape = &st
        .info(name)
        .with_context(|| format!("missing {name}"))?
        .shape;
    let raw = st.get(name, Dtype::F32, shape)?;
    let (grid, data) = match (fused_count, shape.as_slice()) {
        (Some(n), [e, rest @ ..]) if *e == n => {
            let stride = raw.len() / n;
            (rest, &raw[expert * stride..(expert + 1) * stride])
        }
        _ => (shape.as_slice(), raw),
    };
    let nr = rows.div_ceil(128);
    let nc = cols.div_ceil(128);
    let bytes = nr * nc * 4;
    if data.len() == 4 {
        for _ in 0..nr * nc {
            dst.extend_from_slice(data);
        }
    } else if fused_count.is_some() && projection < 2 && grid == [2 * nr, nc] {
        dst.extend_from_slice(&data[projection * bytes..(projection + 1) * bytes]);
    } else if fused_count.is_some() && projection < 2 && grid == [(2 * rows).div_ceil(128), nc] {
        // Use the full fused grid and shift up's row origin.
        dst.extend_from_slice(data);
        return Ok(projection * rows);
    } else {
        ensure!(
            grid == [nr, nc] && (fused_count.is_none() || projection == 2),
            "{name}: unsupported FP8 scale shape {shape:?} for {rows}x{cols} projection"
        );
        dst.extend_from_slice(data);
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    staging: &DeviceBuffer,
    st: &Safetensors,
    layer: &str,
    fused: bool,
    experts: usize,
    h: usize,
    full_inter: usize,
    inter: usize,
    rank: usize,
) -> Result<DevExperts> {
    ensure!(
        h.is_multiple_of(32) && inter.is_multiple_of(32),
        "Qwen4 MXFP8 requires hidden size {h} and local expert width {inter} divisible by 32"
    );
    ensure!(
        h > 0 && inter > 0 && (rank + 1) * inter <= full_inter,
        "invalid Qwen4 MXFP8 shard"
    );
    let repacked = h.is_multiple_of(64) && inter.is_multiple_of(64);
    let n = experts * h * inter;
    let w13 = DeviceBuffer::alloc(ctx, 2 * n)?;
    let w13_scale = DeviceBuffer::alloc(ctx, 2 * n / 32)?;
    let w2 = DeviceBuffer::alloc(ctx, n)?;
    let w2_scale = DeviceBuffer::alloc(ctx, n / 32)?;
    // Bound temporary host memory and reuse the existing device repack buffer.
    let batch = (staging.len() / (h * inter)).min(32);
    ensure!(batch > 0, "insufficient MXFP8 staging space");
    let mut weights = Vec::with_capacity(batch * h * inter);
    let mut scales = Vec::new();
    let scale_buf = DeviceBuffer::alloc(
        ctx,
        batch * h.div_ceil(128) * (2 * full_inter).div_ceil(128) * 4,
    )?;
    for (projection, proj) in ["gate_proj", "up_proj", "down_proj"]
        .into_iter()
        .enumerate()
    {
        let down = projection == 2;
        let (full_rows, full_cols, rows, cols, row0, col0) = if down {
            (h, full_inter, h, inter, 0, rank * inter)
        } else {
            (full_inter, h, inter, h, rank * inter, 0)
        };
        let fused_name = format!(
            "{layer}.mlp.experts.{}",
            if down { "down_proj" } else { "gate_up_proj" }
        );
        let fused_weights = if fused {
            Some(st.get(
                &fused_name,
                Dtype::F8E4M3,
                &[experts, if down { h } else { 2 * full_inter }, full_cols],
            )?)
        } else {
            None
        };
        let (codes, dst_scales, stride) = if down {
            (w2.ptr(), w2_scale.ptr(), h * inter)
        } else {
            (w13.ptr(), w13_scale.ptr(), 2 * h * inter)
        };
        for first in (0..experts).step_by(batch) {
            weights.clear();
            scales.clear();
            let count = batch.min(experts - first);
            let mut row_offset = 0;
            for ei in first..first + count {
                let (w, scale_name) = if let Some(all) = fused_weights {
                    let idx = if down { ei } else { 2 * ei + projection };
                    let size = full_rows * full_cols;
                    (
                        &all[idx * size..(idx + 1) * size],
                        format!("{fused_name}_scale_inv"),
                    )
                } else {
                    let name = format!("{layer}.mlp.experts.{ei}.{proj}.weight");
                    (
                        st.get(&name, Dtype::F8E4M3, &[full_rows, full_cols])?,
                        format!("{name}_scale_inv"),
                    )
                };
                row_offset = append_scales(
                    &mut scales,
                    st,
                    &scale_name,
                    ei,
                    fused.then_some(experts),
                    projection,
                    full_rows,
                    full_cols,
                )?;
                if cols == full_cols {
                    weights.extend_from_slice(&w[row0 * cols..(row0 + rows) * cols]);
                } else {
                    for row in w.chunks_exact(full_cols) {
                        weights.extend_from_slice(&row[col0..col0 + cols]);
                    }
                }
            }
            let scale_cols = full_cols.div_ceil(128);
            let scale_rows = scales.len() / (count * scale_cols * 4);
            staging.write_async(0, &weights, stream)?;
            scale_buf.write_async(0, &scales, stream)?;
            let mut args = Q4PackMxfp8Args {
                src: staging.ptr(),
                scales: scale_buf.ptr(),
                codes: codes + (first * stride) as u64,
                dst_scales: dst_scales + (first * stride / 32) as u64,
                rows: rows as i32,
                cols: cols as i32,
                scale_rows: scale_rows as i32,
                scale_cols: scale_cols as i32,
                row_offset: (row0 + row_offset) as i32,
                col_offset: col0 as i32,
                projection: projection as i32,
                repack: i32::from(repacked),
            };
            let cfg = LaunchConfig::new(
                [(rows * cols).div_ceil(256) as u32, count as u32, 1],
                [256, 1, 1],
                stream,
            );
            unsafe { kernels.launch("q4_pack_mxfp8_experts", &cfg, &mut args)? };
            // Keep both host slices alive and immutable until the batch is consumed.
            stream.synchronize()?;
            if fused_weights.is_none() {
                for ei in first..first + count {
                    let name = format!("{layer}.mlp.experts.{ei}.{proj}.weight");
                    if let Ok(raw) = st.get(&name, Dtype::F8E4M3, &[full_rows, full_cols]) {
                        advise_dontneed_mmap_slice(raw);
                    }
                }
            }
        }
        if let Some(all) = fused_weights {
            if down || projection == 1 {
                advise_dontneed_mmap_slice(all);
            }
        }
    }
    Ok(DevExperts::Mxfp8 {
        w13,
        w13_scale,
        w2,
        w2_scale,
        repacked,
    })
}
