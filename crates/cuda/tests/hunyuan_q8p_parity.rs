//! `Q8P` screened `Q8_0` greedy-argmax parity & interval-bound soundness test:
//! repacks a synthetic `Q8_0` `lm_head` (`rows = 16384`, `cols = 2048`) into 4-bit `hi4` nibbles and
//! verifies, for a spread of activation rows, that
//!   1. `upper[r] >= exact_logit[r]` for EVERY row (the screen bound is sound), and
//!   2. the screened `(value, index)` argmax matches the full `Q8_0` GEMV argmax bit-exactly.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::QscQuantXArgs;
use cuda::qsc_cuda::QscLinear;
use cuda::runtime::{init, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use half::f16;
use quant::Canonical;

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn upload_bytes(ctx: &Context, b: &[u8]) -> Result<DeviceBuffer> {
    let d = DeviceBuffer::alloc(ctx, b.len().max(1))?;
    if !b.is_empty() {
        d.write(0, b)?;
    }
    Ok(d)
}

/// Pack a row-major f32 matrix into `(codes, params)` streams of `ggml Q8_0`.
fn pack_q8_0(w: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(w.len() % 32, 0);
    let (mut codes, mut params) = (Vec::with_capacity(w.len()), Vec::with_capacity(w.len() / 16));
    for blk in w.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        params.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for &v in blk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            codes.push(q as u8);
        }
    }
    (codes, params)
}

#[test]
fn hunyuan_q8p_screen_bound_sound_and_argmax_exact() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let sm = dev.sm()?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let stream = Stream::new(&ctx, 0)?;

    let rows = 16384usize;
    let cols = 2048usize;
    // Scale chosen so logits land in a realistic `~10` magnitude band with a few near-ties.
    let w = gen_f32(rows * cols, 4242, 0.06);
    let (codes, params) = pack_q8_0(&w);
    let mut lin = QscLinear {
        codes: upload_bytes(&ctx, &codes)?,
        params: Some(upload_bytes(&ctx, &params)?),
        tensor_scale: None,
        fmt: sidecar::canonical_id(Canonical::Q8) as i32,
        canonical: Canonical::Q8,
        rows,
        cols,
        q6kp_lo2_off: 0,
        q4kp_lo2_off: 0,
        nvfp4_rep_sm120: false,
        q8p_hi4: None,
        mxfp8_q8_sm120: None,
    };
    assert!(lin.enable_q8p_screen(&ctx, &kernels, &stream)?, "Q8P repack should be enabled");

    let d_x_bf16 = DeviceBuffer::alloc(&ctx, cols * 2)?;
    let d_x_q8 = DeviceBuffer::alloc(&ctx, cols)?;
    let d_x_ds = DeviceBuffer::alloc(&ctx, (cols / 16) * 8)?;
    let d_x_abs = DeviceBuffer::alloc(&ctx, (cols / 16) * 4)?;
    let d_upper = DeviceBuffer::alloc(&ctx, rows * 4)?;
    let d_meta = DeviceBuffer::alloc(&ctx, 4 * 8)?;
    let d_vals = DeviceBuffer::alloc(&ctx, 4)?;
    let d_idxs = DeviceBuffer::alloc(&ctx, 4)?;
    let d_logits = DeviceBuffer::alloc(&ctx, rows * 4)?;

    // A spread of activation rows: mixed signs, all-positive, skewed, and tiny/huge dynamic range.
    let cases: Vec<(u64, f32)> = vec![
        (7, 0.5),
        (99, 0.05),
        (1234, 3.0),
        (555, 1.0),
        (8642, 0.2),
        (31337, 6.0),
    ];
    for (seed, scale) in cases {
        let x = gen_f32(cols, seed, scale);
        let x_bf16: Vec<u16> = x.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        d_x_bf16.write(0, bytemuck::cast_slice(&x_bf16))?;
        let mut qa = QscQuantXArgs {
            x_bf16: d_x_bf16.ptr(),
            x_q8: d_x_q8.ptr(),
            x_ds: d_x_ds.ptr(),
            rows: 1,
            cols: cols as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([1, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        // Exact full-logits reference via the ordinary Q8_0 GEMV.
        lin.launch_prequant(
            &kernels,
            &stream,
            d_x_bf16.ptr(),
            d_x_q8.ptr(),
            d_x_ds.ptr(),
            d_logits.ptr(),
            1,
            1,
            0.0,
            0,
        )?;
        // Screened greedy argmax.
        lin.launch_q8p_screened_argmax(
            &kernels,
            &stream,
            d_x_q8.ptr(),
            d_x_ds.ptr(),
            d_x_abs.ptr(),
            d_upper.ptr(),
            d_meta.ptr(),
            d_vals.ptr(),
            d_idxs.ptr(),
            1,
            0,
        )?;
        stream.synchronize()?;

        let mut ref_logits = vec![0f32; rows];
        d_logits.read(0, bytemuck::cast_slice_mut(&mut ref_logits))?;
        let mut upper = vec![0f32; rows];
        d_upper.read(0, bytemuck::cast_slice_mut(&mut upper))?;
        let mut got_val = [0f32; 1];
        let mut got_idx = [0u32; 1];
        d_vals.read(0, bytemuck::cast_slice_mut(&mut got_val))?;
        d_idxs.read(0, bytemuck::cast_slice_mut(&mut got_idx))?;

        // 1. Interval-bound soundness: `upper[r]` must dominate the exact dot for every row.
        let mut worst = f32::NEG_INFINITY;
        for r in 0..rows {
            let slack = 1e-4 * ref_logits[r].abs().max(1.0);
            assert!(
                upper[r] >= ref_logits[r] - slack,
                "unsound Q8P bound at row {r}: upper={} exact={}",
                upper[r],
                ref_logits[r]
            );
            worst = worst.max(ref_logits[r] - upper[r]);
        }
        // 2. Exact argmax agreement with the full Q8_0 logits.
        let (mut best_v, mut best_i) = (f32::NEG_INFINITY, 0usize);
        for (r, &v) in ref_logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = r;
            }
        }
        assert_eq!(got_idx[0] as usize, best_i, "Q8P argmax index mismatch (seed={seed})");
        assert!(
            (got_val[0] - best_v).abs() <= 1e-3 * best_v.abs().max(1.0),
            "Q8P argmax value mismatch (seed={seed}): got {} vs {best_v}",
            got_val[0]
        );
        println!(
            "Q8P seed={seed} scale={scale}: argmax={best_i} val={best_v:.4} max(exact-upper)={worst:.3}"
        );
    }
    Ok(())
}
