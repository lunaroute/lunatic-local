//! Per-128-block int8 weight repacking for the RDNA 3/3.5 decision-engine WMMA kernel.
//!
//! The Vulkan decision engines normally apply per-32-block weight and activation scales inside
//! every K step of the int8 GEMM. On RDNA that epilogue dominates the kernel. Repacking each
//! dense weight row into int8 codes with one f32 scale per 128 weights lets `gemm_decider_i8_128`
//! accumulate four 32-blocks in int32 WMMA and scale once per 128 K, while activations keep the
//! existing contiguous int8 code layout with a per-128 scale vector.
//!
//! Only enabled on RDNA int8-WMMA GPUs when the repacked weights fit comfortably in the device
//! heap (`LUNATIC_DECIDER_B256=0` opts out); Intel Xe keeps its XMX path and Metal its NAX path.

use crate::flint::read_weight_scale_scalar;
use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use half::f16;
use quant::{dequant_row, Canonical};
use vk::{Buf, Gpu};

pub(crate) const BLOCK: usize = 128;

pub(crate) fn is_int8_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Q8 | Canonical::Iq4Xs)
}

/// Per-tensor eligibility: Q8_0 repacks at the same memory size; other int8-canon formats
/// expand to 1 byte/weight, so only convert them when K is small enough that the weight traffic
/// stays out of the large-matrix regime (Nemotron/Perplexity FFN down 14K+ K keeps the packed
/// on-the-fly kernel).
pub(crate) fn eligible(c: Canonical, k: usize) -> bool {
    is_int8_canon(c) && (c == Canonical::Q8 || k <= 12_288)
}

/// True when every dense `blk.*` int8-canon tensor is eligible (used by pplx to keep one
/// model-wide quantizer mode).
pub(crate) fn all_eligible(g: &Gguf) -> bool {
    for t in &g.tensors {
        if !t.name.starts_with("blk.") || t.dims.len() < 2 {
            continue;
        }
        let Some(canon) = t.ty.and_then(Canonical::from_ggml) else { continue };
        if !is_int8_canon(canon) {
            continue;
        }
        let k = t.dims[0] as usize;
        if k % BLOCK != 0 || !eligible(canon, k) {
            return false;
        }
    }
    true
}

/// True when the RDNA 128-block int8 fast path is selected for this GGUF. The budget check sums
/// the repacked `blk.*` dense weights and requires 1 GiB of heap headroom.
pub(crate) fn enabled(gpu: &Gpu, g: &Gguf) -> bool {
    if !gpu.coop_mat_i8_rdna3 {
        return false;
    }
    if std::env::var("LUNATIC_DECIDER_B256").map(|v| v == "0").unwrap_or(false) {
        return false;
    }
    let mut total = 0u64;
    for t in &g.tensors {
        if !t.name.starts_with("blk.") || t.dims.len() < 2 {
            continue;
        }
        let Some(canon) = t.ty.and_then(Canonical::from_ggml) else { continue };
        if !is_int8_canon(canon) {
            continue;
        }
        let k = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        if k % BLOCK != 0 || !eligible(canon, k) {
            continue;
        }
        total += (rows * k) as u64 + (rows * (k / BLOCK) * 4) as u64;
    }
    total > 0 && total.saturating_add(1u64 << 30) <= gpu.device_local_heap_bytes()
}

pub(crate) struct B256Weight {
    pub codes: usize,
    pub scales: usize,
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
}

/// Dequantize one GGUF dense tensor and re-quantize each row into int8 codes with a per-128
/// f32 scale. Returns `None` for tensors/formats that are not part of the int8 fast path.
pub(crate) fn try_upload(
    gpu: &Gpu,
    g: &Gguf,
    name: &str,
    keep: &mut Vec<Buf>,
) -> Result<Option<B256Weight>> {
    let Some(t) = g.tensors.iter().find(|t| t.name == name) else {
        return Ok(None);
    };
    let Some(canon) = t.ty.and_then(Canonical::from_ggml) else {
        return Ok(None);
    };
    if !is_int8_canon(canon) || t.dims.len() < 2 {
        return Ok(None);
    }
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    if k == 0 || rows == 0 || k % BLOCK != 0 || !eligible(canon, k) {
        return Ok(None);
    }
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let row_bytes = (k / be) * bb;
    let raw = g
        .tensor_bytes(name)
        .with_context(|| format!("read tensor {name}"))?;
    ensure!(
        raw.len() >= rows * row_bytes,
        "tensor {name} too small: {} < {}",
        raw.len(),
        rows * row_bytes
    );
    let tensor_scale = read_weight_scale_scalar(g, name)?;
    let mut codes = vec![0u8; rows * k];
    let mut scales = vec![0f32; rows * (k / BLOCK)];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 24);
    let rows_per = rows.div_ceil(nthreads).max(1);
    std::thread::scope(|scope| {
        for (ci, (cchunk, schunk)) in codes
            .chunks_mut(rows_per * k)
            .zip(scales.chunks_mut(rows_per * (k / BLOCK)))
            .enumerate()
        {
            let r0 = ci * rows_per;
            let nr = cchunk.len() / k;
            scope.spawn(move || {
                if canon == Canonical::Q8 {
                    // Q8_0: each 32-block is an F16 scale + 32 int8 codes; fold four blocks into
                    // one 128-block scale D = max(d_b), re-rounding codes by d_b / D without a
                    // float dequant pass.
                    for lr in 0..nr {
                        let r = r0 + lr;
                        let rb = &raw[r * row_bytes..(r + 1) * row_bytes];
                        for blk in 0..k / BLOCK {
                            let b0 = blk * 4;
                            let mut dmax = 0f32;
                            let mut ds = [0f32; 4];
                            for j in 0..4 {
                                let off = (b0 + j) * 34;
                                let d = f16::from_bits(u16::from_le_bytes([rb[off], rb[off + 1]])).to_f32();
                                ds[j] = d;
                                dmax = dmax.max(d);
                            }
                            let dnew = dmax * tensor_scale;
                            schunk[lr * (k / BLOCK) + blk] = dnew;
                            let inv = if dmax > 0.0 { 1.0 / dmax } else { 0.0 };
                            for j in 0..4 {
                                let off = (b0 + j) * 34;
                                let ratio = ds[j] * inv;
                                let dst = lr * k + blk * BLOCK + j * 32;
                                for q in 0..32 {
                                    let c = rb[off + 2 + q] as i8 as f32;
                                    cchunk[dst + q] =
                                        (c * ratio).round().clamp(-127.0, 127.0) as i8 as u8;
                                }
                            }
                        }
                    }
                } else {
                    let mut w = vec![0f32; k];
                    for lr in 0..nr {
                        let r = r0 + lr;
                        dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut w);
                        if (tensor_scale - 1.0).abs() > f32::EPSILON {
                            for v in &mut w {
                                *v *= tensor_scale;
                            }
                        }
                        for blk in 0..k / BLOCK {
                            let sl = &mut w[blk * BLOCK..(blk + 1) * BLOCK];
                            let amax = sl.iter().fold(0f32, |a, &v| a.max(v.abs()));
                            let d = amax / 127.0;
                            schunk[lr * (k / BLOCK) + blk] = d;
                            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                            for (j, &v) in sl.iter().enumerate() {
                                cchunk[lr * k + blk * BLOCK + j] =
                                    ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                            }
                        }
                    }
                }
            });
        }
    });
    let bc = gpu.alloc((codes.len() as u64).max(4))?;
    gpu.write_buf(&bc, &codes)?;
    keep.push(bc);
    let ci = keep.len() - 1;
    let bs = gpu.alloc((scales.len() * 4).max(4) as u64)?;
    gpu.write_buf(&bs, bytemuck::cast_slice(&scales))?;
    keep.push(bs);
    let si = keep.len() - 1;
    Ok(Some(B256Weight { codes: ci, scales: si, canon, k: k as u32, rows: rows as u32 }))
}
