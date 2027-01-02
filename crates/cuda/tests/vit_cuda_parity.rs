//! Unit & GPU parity tests for native zero-cuBLAS CUDA Vision Encoder (`vit_ops.cu` + `VisionEncoderCuda`).
#![cfg(feature = "cuda")]

use cuda::params::AsrOpArgs;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};

fn test_device() -> Option<Device> {
    if !cuda::runtime::has_cuda_gpu() {
        return None;
    }
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    match Device::get(ord) {
        Ok(dev) => Some(dev),
        Err(e) if cuda::runtime::require_gpu_requested() => panic!("CUDA device {ord} required: {e}"),
        Err(_) => None,
    }
}

#[test]
fn vit_ops_cubin_is_embedded_for_each_build_target() {
    assert!(!cuda::CUBIN_TABLES.is_empty(), "expected at least one embedded CUDA architecture");
    for &(sm, cubins) in cuda::CUBIN_TABLES {
        let found = cubins.iter().find(|&&(name, _)| name == "vit_ops");
        assert!(found.is_some(), "vit_ops cubin missing for {sm:?}");
        assert!(found.unwrap().1.len() > 1024, "vit_ops cubin unexpectedly tiny for {sm:?}");
    }
}

fn alloc_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, bytes: usize) -> usize {
    keep.push(DeviceBuffer::alloc(ctx, bytes.max(16)).unwrap());
    keep.len() - 1
}

fn upload_bytes_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, data: &[u8]) -> usize {
    let b = DeviceBuffer::alloc(ctx, data.len().max(16)).unwrap();
    if !data.is_empty() {
        b.write(0, data).unwrap();
    }
    keep.push(b);
    keep.len() - 1
}

fn upload_f32_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, data: &[f32]) -> usize {
    upload_bytes_buf(keep, ctx, bytemuck::cast_slice(data))
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_f16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect()
}

fn from_f16_bits(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn vit_gemm_hmma_128x128_and_fused_epilogue_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Non-multiple-of-128 M and N to stress CTA edge masking + odd-tile epilogue!
    for &(m_rows, n_tok, k, act, out_f16) in &[
        (160usize, 137usize, 96usize, 0u32, false),
        (272usize, 193usize, 128usize, 1u32, true), // gelu_tanh
        (144usize, 73usize, 64usize, 2u32, true),   // gelu_erf
    ] {
        let w_f32 = det_f32(101 + m_rows as u64, m_rows * k, 0.3);
        let x_f32 = det_f32(202 + n_tok as u64, n_tok * k, 0.5);
        let b_f32 = det_f32(303 + k as u64, m_rows, 0.2);

        let w_f16 = to_f16_bits(&w_f32);
        let x_f16 = to_f16_bits(&x_f32);
        let w_q = from_f16_bits(&w_f16);
        let x_q = from_f16_bits(&x_f16);

        let mut cpu = vec![0.0f32; n_tok * m_rows];
        for n in 0..n_tok {
            for m in 0..m_rows {
                let mut acc = b_f32[m];
                for j in 0..k {
                    acc += x_q[n * k + j] * w_q[m * k + j];
                }
                cpu[n * m_rows + m] = match act {
                    1 => {
                        let z = (0.7978845608028654f32 * (acc + 0.044715f32 * acc * acc * acc))
                            .clamp(-10.0, 10.0);
                        0.5 * acc * (1.0 + z.tanh())
                    }
                    2 => {
                        // Abramowitz & Stegun / libm erff
                        let e = unsafe { libm_erff(acc * 0.7071067811865475f32) };
                        0.5 * acc * (1.0 + e)
                    }
                    _ => acc,
                };
            }
        }

        let mut keep = Vec::new();
        let iw = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&w_f16));
        let ix = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&x_f16));
        let ib = upload_f32_buf(&mut keep, &ctx, &b_f32);
        let io = alloc_buf(&mut keep, &ctx, n_tok * m_rows * if out_f16 { 2 } else { 4 });

        let mut args = AsrOpArgs {
            b0: keep[iw].ptr(),
            b1: keep[ix].ptr(),
            b2: keep[io].ptr(),
            b3: keep[ib].ptr(),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            ..Default::default()
        };
        let kname = if out_f16 { "vit_gemm_hmma_128x128_f16" } else { "vit_gemm_hmma_128x128_f32" };
        let grid = [(m_rows as u32).div_ceil(128), (n_tok as u32).div_ceil(128), 1];
        unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut args).unwrap() };
        stream.synchronize().unwrap();

        let gpu = if out_f16 {
            let mut raw = vec![0u16; n_tok * m_rows];
            keep[io].read(0, bytemuck::cast_slice_mut(&mut raw)).unwrap();
            from_f16_bits(&raw)
        } else {
            let mut raw = vec![0.0f32; n_tok * m_rows];
            keep[io].read(0, bytemuck::cast_slice_mut(&mut raw)).unwrap();
            raw
        };
        let cos = cosine(&cpu, &gpu);
        let max_err = cpu.iter().zip(gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            cos > 0.99999 && max_err < if out_f16 { 0.02 } else { 0.005 },
            "vit_gemm({m_rows}x{n_tok}x{k}, act={act}, f16={out_f16}): cos={cos:.6} max_err={max_err:.5}"
        );
    }
}

unsafe extern "C" {
    #[link_name = "erff"]
    fn libm_erff(x: f32) -> f32;
}

/// Split-K (`grid.z = split` partial planes + `vit_splitk_reduce`) must agree with the unsplit
/// `128x128` GEMM and be deterministic (fixed reduction order).
#[test]
fn vit_gemm_splitk_matches_unsplit_and_is_deterministic() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    for &(m_rows, n_tok, k, act, out_f16, split) in &[
        (384usize, 130usize, 1536usize, 0u32, false, 4usize), // `wo`-like, odd N tail
        (200usize, 71usize, 8960usize, 0u32, false, 8usize),  // `down`-like long K
        (512usize, 200usize, 1536usize, 2u32, true, 2usize),  // gelu_erf, F16 out
        (136usize, 64usize, 608usize, 1u32, true, 3usize),    // gelu_tanh, non-power-of-2 split
    ] {
        let w_f16 = to_f16_bits(&det_f32(101 + m_rows as u64, m_rows * k, 0.3));
        let x_f16 = to_f16_bits(&det_f32(202 + n_tok as u64, n_tok * k, 0.5));
        let b_f32 = det_f32(303 + k as u64, m_rows, 0.2);
        let nm = n_tok * m_rows;
        let obytes = nm * if out_f16 { 2 } else { 4 };

        let mut keep = Vec::new();
        let iw = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&w_f16));
        let ix = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&x_f16));
        let ib = upload_f32_buf(&mut keep, &ctx, &b_f32);
        let io_ref = alloc_buf(&mut keep, &ctx, obytes);
        let io_a = alloc_buf(&mut keep, &ctx, obytes);
        let io_b = alloc_buf(&mut keep, &ctx, obytes);
        let ipart = alloc_buf(&mut keep, &ctx, split * nm * 4);

        let gk = if out_f16 { "vit_gemm_hmma_128x128_f16" } else { "vit_gemm_hmma_128x128_f32" };
        let mk_args = |b2: u64, a4: u32| AsrOpArgs {
            b0: keep[iw].ptr(),
            b1: keep[ix].ptr(),
            b2,
            b3: keep[ib].ptr(),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            a4,
            ..Default::default()
        };
        let base_grid = [(m_rows as u32).div_ceil(128), (n_tok as u32).div_ceil(128)];
        let run_split = |out_idx: usize| {
            let mut a2 = mk_args(keep[ipart].ptr(), split as u32);
            unsafe {
                kernels
                    .launch(
                        gk,
                        &LaunchConfig::new([base_grid[0], base_grid[1], split as u32], [256, 1, 1], &stream),
                        &mut a2,
                    )
                    .unwrap();
            }
            let mut rargs = AsrOpArgs {
                b0: keep[ipart].ptr(),
                b1: keep[ib].ptr(),
                b2: keep[out_idx].ptr(),
                a0: split as u32,
                a1: nm as u32,
                a2: u32::from(out_f16),
                a3: act,
                a4: m_rows as u32,
                ..Default::default()
            };
            unsafe {
                kernels
                    .launch(
                        "vit_splitk_reduce",
                        &LaunchConfig::new([(nm / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1], &stream),
                        &mut rargs,
                    )
                    .unwrap();
            }
        };
        let mut args = mk_args(keep[io_ref].ptr(), 1);
        unsafe {
            kernels
                .launch(
                    gk,
                    &LaunchConfig::new([base_grid[0], base_grid[1], 1], [256, 1, 1], &stream),
                    &mut args,
                )
                .unwrap();
        }
        run_split(io_a);
        run_split(io_b);
        stream.synchronize().unwrap();

        let read = |idx: usize| -> Vec<u8> {
            let mut raw = vec![0u8; obytes];
            keep[idx].read(0, &mut raw).unwrap();
            raw
        };
        let r_ref = read(io_ref);
        let r_a = read(io_a);
        let r_b = read(io_b);
        assert!(r_a == r_b, "splitk reduce is not deterministic ({m_rows}x{n_tok}x{k}, split={split})");
        let to_f32 = |raw: &[u8]| -> Vec<f32> {
            if out_f16 {
                let bits: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                from_f16_bits(&bits)
            } else {
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            }
        };
        let want = to_f32(&r_ref);
        let got = to_f32(&r_a);
        let cos = cosine(&want, &got);
        let max_err = want.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        // F16 outputs quantize to `~4e-3` steps around magnitude 8, so allow one F16 ulp there.
        let tol = if out_f16 { 0.02 } else { 1e-3 };
        assert!(
            cos > 0.99999 && max_err < tol,
            "splitk ({m_rows}x{n_tok}x{k}, act={act}, f16={out_f16}, split={split}): cos={cos:.7} max_err={max_err:.3e}"
        );
    }
}

/// Per-row int8 activation quantization (`vit_quant_rows_q8`) and the W8A8 `IMMA.16832` GEMM
/// (`vit_gemm_imma32_q8_128x128_*`) against a CPU int8 reference, including non-multiple-of-128
/// shapes, all three activations, F16/F32 output and Split-K determinism.
#[test]
fn vit_q8_quant_and_imma_gemm_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // CPU per-row int8 quantization (must match `vit_quant_rows_q8` exactly).
    let quant_rows = |x: &[f32], rows: usize, cols: usize| -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; rows * cols];
        let mut sc = vec![0f32; rows];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sc[r] = d;
            for (j, &v) in row.iter().enumerate() {
                q[r * cols + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        (q, sc)
    };

    // 1. Quantizer: GPU codes/scales must equal the CPU reference bit-for-bit.
    for &(rows, cols) in &[(3usize, 64usize), (5usize, 160usize), (2usize, 1536usize)] {
        let x_f32: Vec<f32> = det_f32(71 + cols as u64, rows * cols, 0.8);
        let x_bits = to_f16_bits(&x_f32);
        let x_q = from_f16_bits(&x_bits);
        let (want_q, want_s) = quant_rows(&x_q, rows, cols);
        let mut keep = Vec::new();
        let ix = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&x_bits));
        let iq = alloc_buf(&mut keep, &ctx, rows * cols);
        let is = alloc_buf(&mut keep, &ctx, rows * 4);
        let mut args = AsrOpArgs {
            b0: keep[ix].ptr(),
            b1: keep[iq].ptr(),
            b2: keep[is].ptr(),
            a0: cols as u32,
            a1: rows as u32,
            ..Default::default()
        };
        unsafe {
            kernels
                .launch(
                    "vit_quant_rows_q8",
                    &LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], &stream),
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut gq = vec![0i8; rows * cols];
        let mut gs = vec![0f32; rows];
        keep[iq].read(0, bytemuck::cast_slice_mut(&mut gq)).unwrap();
        keep[is].read(0, bytemuck::cast_slice_mut(&mut gs)).unwrap();
        assert!(gq == want_q, "quant codes mismatch ({rows}x{cols})");
        assert!(gs == want_s, "quant scales mismatch ({rows}x{cols}): {gs:?} vs {want_s:?}");
    }

    // 2. W8A8 GEMM vs CPU (int8 codes x scales), incl. tails, acts, F16/F32 and Split-K.
    for &(m_rows, n_tok, k, act, out_f16, split) in &[
        (136usize, 130usize, 96usize, 0u32, false, 1usize),  // odd M/N/K tails
        (272usize, 193usize, 128usize, 1u32, true, 1usize),  // gelu_tanh, F16
        (144usize, 73usize, 64usize, 2u32, true, 1usize),    // gelu_erf
        (200usize, 126usize, 160usize, 0u32, false, 3usize), // Split-K (K tail 160 = 128 + 32)
        (384usize, 256usize, 608usize, 2u32, true, 2usize),  // patch-like K, gelu_erf, split
    ] {
        let w_bits = to_f16_bits(&det_f32(111 + m_rows as u64, m_rows * k, 0.3));
        let x_bits = to_f16_bits(&det_f32(211 + n_tok as u64, n_tok * k, 0.5));
        let b_f32 = det_f32(311 + k as u64, m_rows, 0.2);
        let (wq, ws) = quant_rows(&from_f16_bits(&w_bits), m_rows, k);
        let (xq, xs) = quant_rows(&from_f16_bits(&x_bits), n_tok, k);

        // CPU reference from the quantized codes + scales.
        let mut want = vec![0f32; n_tok * m_rows];
        for t in 0..n_tok {
            for f in 0..m_rows {
                let mut dot = 0i64;
                for j in 0..k {
                    dot += wq[f * k + j] as i64 * xq[t * k + j] as i64;
                }
                let mut v = dot as f32 * ws[f] * xs[t] + b_f32[f];
                v = match act {
                    1 => {
                        let z = (0.7978845608028654f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
                        0.5 * v * (1.0 + z.tanh())
                    }
                    2 => 0.5 * v * (1.0 + unsafe { libm_erff(v * 0.7071067811865475f32) }),
                    _ => v,
                };
                want[t * m_rows + f] = if out_f16 { half::f16::from_f32(v).to_f32() } else { v };
            }
        }

        let nm = n_tok * m_rows;
        let obytes = nm * if out_f16 { 2 } else { 4 };
        let mut keep = Vec::new();
        let iwc = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&wq));
        let iws = upload_f32_buf(&mut keep, &ctx, &ws);
        let ixc = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&xq));
        let ixs = upload_f32_buf(&mut keep, &ctx, &xs);
        let ib = upload_f32_buf(&mut keep, &ctx, &b_f32);
        let io = alloc_buf(&mut keep, &ctx, obytes);
        let ipart = alloc_buf(&mut keep, &ctx, split * nm * 4);
        let kname = if out_f16 { "vit_gemm_imma32_q8_128x128_f16" } else { "vit_gemm_imma32_q8_128x128_f32" };
        let mut args = AsrOpArgs {
            b0: keep[iwc].ptr(),
            b1: keep[iws].ptr(),
            b2: keep[ixc].ptr(),
            b3: keep[ixs].ptr(),
            b4: keep[io].ptr(),
            b5: keep[ib].ptr(),
            b6: keep[ipart].ptr(),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            a4: split as u32,
            ..Default::default()
        };
        let grid = [(m_rows as u32).div_ceil(128), (n_tok as u32).div_ceil(128), split as u32];
        unsafe {
            kernels
                .launch(kname, &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut args)
                .unwrap();
        }
        if split > 1 {
            let mut rargs = AsrOpArgs {
                b0: keep[ipart].ptr(),
                b1: keep[ib].ptr(),
                b2: keep[io].ptr(),
                a0: split as u32,
                a1: nm as u32,
                a2: u32::from(out_f16),
                a3: act,
                a4: m_rows as u32,
                ..Default::default()
            };
            unsafe {
                kernels
                    .launch(
                        "vit_splitk_reduce",
                        &LaunchConfig::new([((nm.div_ceil(4) as u32).div_ceil(256)), 1, 1], [256, 1, 1], &stream),
                        &mut rargs,
                    )
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut raw = vec![0u8; obytes];
        keep[io].read(0, &mut raw).unwrap();
        let got: Vec<f32> = if out_f16 {
            let bits: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            from_f16_bits(&bits)
        } else {
            raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let cos = cosine(&want, &got);
        let max_err = want.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            cos > 0.99999 && max_err < if out_f16 { 0.02 } else { 2e-3 },
            "q8 gemm ({m_rows}x{n_tok}x{k}, act={act}, f16={out_f16}, split={split}): cos={cos:.7} max_err={max_err:.4e}"
        );
    }
}

/// The small-N `64x64` tile must be bit-identical to `128x128` (same `BK = 32` k-order and swizzle).
#[test]
fn vit_gemm_hmma_64x64_matches_128x128_and_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    for &(m_rows, n_tok, k, act, out_f16) in &[
        (192usize, 130usize, 8960usize, 0u32, false),
        (136usize, 71usize, 512usize, 2u32, false),
        (160usize, 137usize, 96usize, 1u32, true),
        (288usize, 200usize, 1536usize, 0u32, true),
    ] {
        let w_f16 = to_f16_bits(&det_f32(101 + m_rows as u64, m_rows * k, 0.3));
        let x_f16 = to_f16_bits(&det_f32(202 + n_tok as u64, n_tok * k, 0.5));
        let b_f32 = det_f32(303 + k as u64, m_rows, 0.2);
        let mut keep = Vec::new();
        let iw = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&w_f16));
        let ix = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&x_f16));
        let ib = upload_f32_buf(&mut keep, &ctx, &b_f32);
        let obytes = n_tok * m_rows * if out_f16 { 2 } else { 4 };
        let io128 = alloc_buf(&mut keep, &ctx, obytes);
        let io64 = alloc_buf(&mut keep, &ctx, obytes);

        let mut args = AsrOpArgs {
            b0: keep[iw].ptr(),
            b1: keep[ix].ptr(),
            b2: 0,
            b3: keep[ib].ptr(),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            ..Default::default()
        };
        let (k128, k64) = if out_f16 {
            ("vit_gemm_hmma_128x128_f16", "vit_gemm_hmma_64x64_f16")
        } else if k >= 4096 {
            ("vit_gemm_hmma_128x128_f32", "vit_gemm_hmma_64x64_f32_gm2")
        } else {
            ("vit_gemm_hmma_128x128_f32", "vit_gemm_hmma_64x64_f32")
        };
        unsafe {
            args.b2 = keep[io128].ptr();
            kernels
                .launch(
                    k128,
                    &LaunchConfig::new(
                        [(m_rows as u32).div_ceil(128), (n_tok as u32).div_ceil(128), 1],
                        [256, 1, 1],
                        &stream,
                    ),
                    &mut args,
                )
                .unwrap();
            args.b2 = keep[io64].ptr();
            kernels
                .launch(
                    k64,
                    &LaunchConfig::new(
                        [(m_rows as u32).div_ceil(64), (n_tok as u32).div_ceil(64), 1],
                        [128, 1, 1],
                        &stream,
                    ),
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();

        let read = |idx: usize| -> Vec<u8> {
            let mut raw = vec![0u8; obytes];
            keep[idx].read(0, &mut raw).unwrap();
            raw
        };
        let a = read(io128);
        let b = read(io64);
        assert!(
            a == b,
            "{k64} != {k128} bit-for-bit ({m_rows}x{n_tok}x{k}, act={act}, f16={out_f16})"
        );
    }
}

#[test]
fn vit_fa_hmma_d64_and_d72_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Non-multiple-of-64/32 sequence lengths to stress tail masking in both Q and K/V!
    for &(n_tok, n_heads, d_real, d_pad, kname) in &[
        (101usize, 4usize, 64usize, 64usize, "vit_fa_hmma_d64"),
        (149usize, 4usize, 72usize, 80usize, "vit_fa_hmma_d72"),
    ] {
        let q_f32 = det_f32(501 + d_real as u64, n_heads * n_tok * d_real, 0.7);
        let k_f32 = det_f32(602 + d_real as u64, n_heads * n_tok * d_real, 0.7);
        let v_f32 = det_f32(703 + d_real as u64, n_heads * n_tok * d_real, 0.7);

        let pad_f16 = |src: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let mut out16 = vec![0u16; n_heads * n_tok * d_pad];
            let mut qref = vec![0.0f32; n_heads * n_tok * d_real];
            for h in 0..n_heads {
                for t in 0..n_tok {
                    for d in 0..d_real {
                        let fh = half::f16::from_f32(src[(h * n_tok + t) * d_real + d]);
                        out16[(h * n_tok + t) * d_pad + d] = fh.to_bits();
                        qref[(h * n_tok + t) * d_real + d] = fh.to_f32();
                    }
                }
            }
            (out16, qref)
        };
        let (q16, qq) = pad_f16(&q_f32);
        let (k16, kq) = pad_f16(&k_f32);
        let (v16, vq) = pad_f16(&v_f32);

        let scale = 1.0f32 / (d_real as f32).sqrt();
        let mut cpu = vec![0.0f32; n_tok * n_heads * d_real];
        for h in 0..n_heads {
            for qi in 0..n_tok {
                let mut scores = vec![0.0f32; n_tok];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..n_tok {
                    let mut dot = 0.0f32;
                    for d in 0..d_real {
                        dot += qq[(h * n_tok + qi) * d_real + d] * kq[(h * n_tok + ki) * d_real + d];
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for d in 0..d_real {
                    let mut acc = 0.0f32;
                    for ki in 0..n_tok {
                        acc += (scores[ki] / denom) * vq[(h * n_tok + ki) * d_real + d];
                    }
                    cpu[qi * (n_heads * d_real) + h * d_real + d] = acc;
                }
            }
        }

        let mut keep = Vec::new();
        let iq = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&q16));
        let ik = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&k16));
        let iv = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&v16));
        let io = alloc_buf(&mut keep, &ctx, n_tok * n_heads * d_real * 2);

        let mut args = AsrOpArgs {
            b0: keep[iq].ptr(),
            b1: keep[ik].ptr(),
            b2: keep[iv].ptr(),
            b3: keep[io].ptr(),
            a0: n_tok as u32,
            a1: n_heads as u32,
            f0: scale,
            ..Default::default()
        };
        unsafe {
            kernels
                .launch(
                    kname,
                    &LaunchConfig::new([(n_tok as u32).div_ceil(64), n_heads as u32, 1], [128, 1, 1], &stream),
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut raw = vec![0u16; n_tok * n_heads * d_real];
        keep[io].read(0, bytemuck::cast_slice_mut(&mut raw)).unwrap();
        let gpu = from_f16_bits(&raw);

        let cos = cosine(&cpu, &gpu);
        let max_err = cpu.iter().zip(gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            cos > 0.99995 && max_err < 0.005,
            "{kname} (N={n_tok}, H={n_heads}, D={d_real}): cos={cos:.6} max_err={max_err:.5}"
        );
    }
}

#[test]
fn vit_rope_qkv_and_merge_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Test BOTH Qwen3VL (mode=0, Dh=72->80) and Inkling2v (mode=1, Dh=64->64)
    let n = 17usize;
    let h = 4usize;
    let d = 72usize;
    let d_pad = 80usize;
    let e = h * d;
    let qkv_f32 = det_f32(901, n * 3 * e, 1.0);
    let qkv16 = to_f16_bits(&qkv_f32);
    let qkv_q = from_f16_bits(&qkv16);
    let pos_yx: Vec<u32> = (0..n).flat_map(|i| [(i / 4) as u32, (i % 4) as u32]).collect();

    let mut keep = Vec::new();
    let iqkv = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&qkv16));
    let ipos = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&pos_yx));
    let oq = alloc_buf(&mut keep, &ctx, h * n * d_pad * 2);
    let ok = alloc_buf(&mut keep, &ctx, h * n * d_pad * 2);
    let ov = alloc_buf(&mut keep, &ctx, h * n * d_pad * 2);
    let mut args = AsrOpArgs {
        b0: keep[iqkv].ptr(),
        b1: keep[ipos].ptr(),
        b3: keep[oq].ptr(),
        b4: keep[ok].ptr(),
        b5: keep[ov].ptr(),
        a0: n as u32,
        a1: h as u32,
        a2: d as u32,
        a3: d_pad as u32,
        a4: 0,
        f0: 10000.0,
        ..Default::default()
    };
    unsafe {
        kernels
            .launch("vit_rope_qkv_f16", &LaunchConfig::new([n as u32, h as u32, 1], [128, 1, 1], &stream), &mut args)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut gpu_q = vec![0u16; h * n * d_pad];
    keep[oq].read(0, bytemuck::cast_slice_mut(&mut gpu_q)).unwrap();
    let gpu_qf = from_f16_bits(&gpu_q);

    let mut cpu_qf = vec![0.0f32; h * n * d_pad];
    let half_d = d / 2;
    let qtr_d = d / 4;
    for tok in 0..n {
        let py = pos_yx[tok * 2] as f32;
        let px = pos_yx[tok * 2 + 1] as f32;
        for hi in 0..h {
            for ic in 0..half_d {
                let p = if ic < qtr_d { py } else { px };
                let j = if ic < qtr_d { ic } else { ic - qtr_d };
                let ang = p * 10000.0f32.powf(-2.0 * j as f32 / half_d as f32);
                let (s, c) = ang.sin_cos();
                let q0 = qkv_q[tok * 3 * e + hi * d + ic];
                let q1 = qkv_q[tok * 3 * e + hi * d + ic + half_d];
                cpu_qf[(hi * n + tok) * d_pad + ic] = q0 * c - q1 * s;
                cpu_qf[(hi * n + tok) * d_pad + ic + half_d] = q0 * s + q1 * c;
            }
        }
    }
    let cos = cosine(&cpu_qf, &gpu_qf);
    assert!(cos > 0.99999, "vit_rope_qkv Qwen3VL cos={cos:.6}");
    // Verify padding columns 72..80 are strictly zero
    for hi in 0..h {
        for tok in 0..n {
            for col in d..d_pad {
                assert_eq!(gpu_q[(hi * n + tok) * d_pad + col], 0, "nonzero pad tail!");
            }
        }
    }

    // Also test Inkling2v mode=1 (split Q, K, V, Normal 2D RoPE) + vit_merge_f16 (skip_cls=1)
    let (n2, h2, d2) = (17usize, 4usize, 64usize); // 1 CLS + 4x4 grid
    let e2 = h2 * d2;
    let q_in = to_f16_bits(&det_f32(1101, n2 * e2, 1.0));
    let k_in = to_f16_bits(&det_f32(1102, n2 * e2, 1.0));
    let v_in = to_f16_bits(&det_f32(1103, n2 * e2, 1.0));
    let q_q = from_f16_bits(&q_in);
    let mut pos_wh = vec![0u32, 0u32];
    for y in 0..4u32 {
        for x in 0..4u32 {
            pos_wh.push(x + 1);
            pos_wh.push(y + 1);
        }
    }
    let iq2 = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&q_in));
    let ik2 = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&k_in));
    let iv2 = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&v_in));
    let ip2 = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&pos_wh));
    let oq2 = alloc_buf(&mut keep, &ctx, h2 * n2 * d2 * 2);
    let ok2 = alloc_buf(&mut keep, &ctx, h2 * n2 * d2 * 2);
    let ov2 = alloc_buf(&mut keep, &ctx, h2 * n2 * d2 * 2);
    let mut args2 = AsrOpArgs {
        b0: keep[iq2].ptr(),
        b1: keep[ik2].ptr(),
        b2: keep[iv2].ptr(),
        b3: keep[oq2].ptr(),
        b4: keep[ok2].ptr(),
        b5: keep[ov2].ptr(),
        b6: keep[ip2].ptr(),
        a0: n2 as u32,
        a1: h2 as u32,
        a2: d2 as u32,
        a3: d2 as u32,
        a4: 1,
        f0: 10000.0,
        ..Default::default()
    };
    unsafe {
        kernels
            .launch("vit_rope_qkv_f16", &LaunchConfig::new([n2 as u32, h2 as u32, 1], [128, 1, 1], &stream), &mut args2)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut gq2 = vec![0u16; h2 * n2 * d2];
    keep[oq2].read(0, bytemuck::cast_slice_mut(&mut gq2)).unwrap();
    let gq2f = from_f16_bits(&gq2);
    let mut cq2f = vec![0.0f32; h2 * n2 * d2];
    for tok in 0..n2 {
        let pw = pos_wh[tok * 2] as f32;
        let ph = pos_wh[tok * 2 + 1] as f32;
        for hi in 0..h2 {
            for t in 0..(d2 / 2) {
                let p = if t < d2 / 4 { pw } else { ph };
                let j = if t < d2 / 4 { t } else { t - d2 / 4 };
                let ang = p * 10000.0f32.powf(-2.0 * j as f32 / (d2 / 2) as f32);
                let (s, c) = ang.sin_cos();
                let x0 = q_q[tok * e2 + hi * d2 + 2 * t];
                let x1 = q_q[tok * e2 + hi * d2 + 2 * t + 1];
                cq2f[(hi * n2 + tok) * d2 + 2 * t] = x0 * c - x1 * s;
                cq2f[(hi * n2 + tok) * d2 + 2 * t + 1] = x0 * s + x1 * c;
            }
        }
    }
    assert!(cosine(&cq2f, &gq2f) > 0.99999, "vit_rope_qkv Inkling2v mismatch");

    // Test vit_merge_f16 (skip_cls=1, 4x4 -> 2x2)
    let h_f32 = det_f32(1201, n2 * e2, 1.0);
    let ih = upload_f32_buf(&mut keep, &ctx, &h_f32);
    let om = alloc_buf(&mut keep, &ctx, 4 * (4 * e2) * 2);
    let mut mg = AsrOpArgs {
        b0: keep[ih].ptr(),
        b1: keep[om].ptr(),
        a0: e2 as u32,
        a1: 4,
        a2: 2,
        a3: 1,
        ..Default::default()
    };
    unsafe {
        kernels
            .launch("vit_merge_f16", &LaunchConfig::new([((4 * e2) / 2).div_ceil(256) as u32, 4, 1], [256, 1, 1], &stream), &mut mg)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut gm = vec![0u16; 4 * 4 * e2];
    keep[om].read(0, bytemuck::cast_slice_mut(&mut gm)).unwrap();
    let gmf = from_f16_bits(&gm);
    let mut cmf = vec![0.0f32; 4 * 4 * e2];
    for by in 0..2 {
        for bx in 0..2 {
            let ot = by * 2 + bx;
            for sub in 0..4 {
                let y = by * 2 + (sub >> 1);
                let x = bx * 2 + (sub & 1);
                let st = 1 + y * 4 + x;
                cmf[ot * 4 * e2 + sub * e2..ot * 4 * e2 + (sub + 1) * e2]
                    .copy_from_slice(&h_f32[st * e2..(st + 1) * e2]);
            }
        }
    }
    assert!(cosine(&cmf, &gmf) > 0.99999, "vit_merge_f16 mismatch");
}

#[test]
fn q4_qsa_prep_3d_imrope_matches_cpu() {
    use cuda::params::Q4QsaArgs;
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    let (m, n_head, n_kv, hd, n_rot, ctx_len) = (5usize, 2usize, 1usize, 256usize, 64usize, 16usize);
    let q_gate = det_f32(2001, m * n_head * 2 * hd, 0.7);
    let k_in = det_f32(2002, m * n_kv * hd, 0.7);
    let v_in = det_f32(2003, m * n_kv * hd, 0.7);
    let qk_norms = det_f32(2004, 2 * hd, 1.0);
    let mrope: [(u32, u32, u32); 5] = [(0, 0, 0), (1, 1, 1), (1, 1, 2), (1, 2, 1), (1, 2, 2)];

    let mut frame = vec![0u32; 8 + m * 3];
    frame[0] = 0;
    frame[3] = 0x8000_0000;
    frame[4] = 2; // per-token 3D M-RoPE
    for (i, &(t, y, x)) in mrope.iter().enumerate() {
        frame[8 + i * 3] = t;
        frame[8 + i * 3 + 1] = y;
        frame[8 + i * 3 + 2] = x;
    }

    let mut keep = Vec::new();
    let i_qg = upload_f32_buf(&mut keep, &ctx, &q_gate);
    let i_k = upload_f32_buf(&mut keep, &ctx, &k_in);
    let i_v = upload_f32_buf(&mut keep, &ctx, &v_in);
    let i_qn = upload_f32_buf(&mut keep, &ctx, &qk_norms);
    let i_fr = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&frame));
    let o_q = alloc_buf(&mut keep, &ctx, m * n_head * hd * 4);
    let o_g = alloc_buf(&mut keep, &ctx, m * n_head * hd * 4);
    let o_kv = alloc_buf(&mut keep, &ctx, ctx_len * 2 * n_kv * 128 * 4);

    let mut qa = Q4QsaArgs {
        q_gate: keep[i_qg].ptr(),
        k_in: keep[i_k].ptr(),
        v_in: keep[i_v].ptr(),
        qk_norms: keep[i_qn].ptr(),
        q_out: keep[o_q].ptr(),
        gate_out: keep[o_g].ptr(),
        kv_cache: keep[o_kv].ptr(),
        frame: keep[i_fr].ptr(),
        m: m as i32,
        layer: 0,
        ctx: ctx_len as i32,
        n_head: n_head as i32,
        n_kv: n_kv as i32,
        hd: hd as i32,
        n_rot: n_rot as i32,
        eps: 1e-6,
        rope_base: 10_000_000.0,
        ..Default::default()
    };
    unsafe {
        kernels
            .launch("q4_qsa_prep", &LaunchConfig::new([(n_head + n_kv) as u32, m as u32, 1], [256, 1, 1], &stream), &mut qa)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut gpu_q = vec![0.0f32; m * n_head * hd];
    keep[o_q].read(0, bytemuck::cast_slice_mut(&mut gpu_q)).unwrap();

    // CPU reference with interleaved M-RoPE sections [11, 11, 10, 0]
    let mut cpu_q = vec![0.0f32; m * n_head * hd];
    for mi in 0..m {
        let (pt, py, px) = mrope[mi];
        for h in 0..n_head {
            let src = &q_gate[(mi * n_head + h) * 512..(mi * n_head + h) * 512 + hd];
            let ss: f32 = src.iter().map(|&v| v * v).sum();
            let sc = 1.0f32 / (ss / hd as f32 + 1e-6f32).sqrt();
            let mut normed: Vec<f32> = (0..hd).map(|i| src[i] * sc * qk_norms[i]).collect();
            let half_r = n_rot / 2;
            let orig = normed[..n_rot].to_vec();
            for pair in 0..half_r {
                let pos = match pair % 3 {
                    1 if pair < 33 => py,
                    2 if pair < 30 => px,
                    _ => pt,
                };
                let ang = pos as f32 * 10_000_000.0f32.powf(-2.0 * pair as f32 / n_rot as f32);
                let (s, c) = ang.sin_cos();
                normed[pair] = orig[pair] * c - orig[pair + half_r] * s;
                normed[pair + half_r] = orig[pair] * s + orig[pair + half_r] * c;
            }
            cpu_q[(mi * n_head + h) * hd..(mi * n_head + h + 1) * hd].copy_from_slice(&normed);
        }
    }
    let cos = cosine(&cpu_q, &gpu_q);
    let max_err = cpu_q.iter().zip(gpu_q.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.999999 && max_err < 1e-4, "3D M-RoPE q4_qsa_prep mismatch: cos={cos:.7} max_err={max_err:.6}");
}

#[test]
fn vit_rgb8_pack_and_interp_pos_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("skipping GPU test: no CUDA device");
        return;
    };
    let sm = dev.sm().unwrap();
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();

    // Test Inkling2v with non-aligned rw < pw, rh < ph (padding tail == -1.0!) AND Qwen3Vl merged order!
    for &(is_inkling, rw, rh, pw, ph, ps, n_merge, pos_side) in &[
        (false, 64usize, 32usize, 64usize, 32usize, 16usize, 2usize, 6usize),
        (true, 62usize, 50usize, 80usize, 80usize, 20usize, 2usize, 6usize),
    ] {
        let e = 64usize;
        let nx_p = pw / ps;
        let ny_p = ph / ps;
        let n_pos = nx_p * ny_p + usize::from(is_inkling);
        let kp = (3 * ps * ps).next_multiple_of(32);

        let rgb_u8: Vec<u8> = (0..rw * rh * 3).map(|i| ((i * 73 + 17) & 255) as u8).collect();
        let pos_embd = det_f32(41 + u64::from(is_inkling), pos_side * pos_side * e, 0.5);
        let cls_embd = det_f32(99, e, 0.5);

        let cfg = model::vision::VisionConfig {
            arch: if is_inkling { model::vision::VisionArch::Inkling2v } else { model::vision::VisionArch::Qwen3Vl },
            n_embd: e,
            n_layer: 1,
            n_head: 2,
            d_head: 32,
            n_ff: 128,
            n_ff_pad: 128,
            proj_dim: 64,
            patch_size: ps,
            image_size: 768,
            n_merge,
            eps: 1e-6,
            rope_base: 10000.0,
            use_erf: is_inkling,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 0,
            max_pixels: 1000000,
            pos_emb_h: pos_side,
            pos_emb_w: pos_side,
            use_ij_pos_encoding: true,
            adapter_dim: e * n_merge * n_merge,
            text_rms_eps: 1e-5,
            max_image_tokens: 0,
            is_full_layer: Vec::new(),
        };
        // CPU reference
        let mut rgb_f32 = vec![-1.0f32; pw * ph * 3];
        for y in 0..rh {
            for x in 0..rw {
                for c in 0..3 {
                    rgb_f32[(y * pw + x) * 3 + c] = rgb_u8[(y * rw + x) * 3 + c] as f32;
                }
            }
        }
        for px in rgb_f32.chunks_exact_mut(3) {
            for c in 0..3 {
                px[c] = (px[c] - cfg.image_mean[c] * 255.0) / (cfg.image_std[c] * 255.0);
            }
        }
        let (cpu_patches, cpu_pos, cpu_2d) = model::vision::pack_patches_and_pos(
            &cfg,
            &pos_embd,
            pos_side,
            is_inkling.then_some(cls_embd.as_slice()),
            kp,
            &rgb_f32,
            pw,
            nx_p,
            ny_p,
        );

        let norm_params: [f32; 6] = [
            1.0 / (255.0 * cfg.image_std[0]),
            1.0 / (255.0 * cfg.image_std[1]),
            1.0 / (255.0 * cfg.image_std[2]),
            -cfg.image_mean[0] / cfg.image_std[0],
            -cfg.image_mean[1] / cfg.image_std[1],
            -cfg.image_mean[2] / cfg.image_std[2],
        ];
        let mut keep = Vec::new();
        let i_rgb = upload_bytes_buf(&mut keep, &ctx, &rgb_u8);
        let i_np = upload_f32_buf(&mut keep, &ctx, &norm_params);
        let i_pe = upload_f32_buf(&mut keep, &ctx, &pos_embd);
        let i_cls = upload_f32_buf(&mut keep, &ctx, &cls_embd);
        let o_pat = alloc_buf(&mut keep, &ctx, n_pos * kp * 2);
        let o_2d = alloc_buf(&mut keep, &ctx, n_pos * 2 * 4);
        let o_h = alloc_buf(&mut keep, &ctx, n_pos * e * 4);

        let mut pa = AsrOpArgs {
            b0: keep[i_rgb].ptr(),
            b1: keep[i_np].ptr(),
            b2: keep[o_pat].ptr(),
            b3: keep[o_2d].ptr(),
            a0: rw as u32,
            a1: rh as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (ps as u32) | ((n_merge as u32) << 16),
            a4: (kp as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        let mut ia = AsrOpArgs {
            b0: keep[i_pe].ptr(),
            b1: if is_inkling { keep[i_cls].ptr() } else { 0 },
            b2: keep[o_h].ptr(),
            a0: e as u32,
            a1: pos_side as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (n_merge as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        unsafe {
            kernels.launch("vit_rgb8_pack_patches", &LaunchConfig::new([n_pos as u32, 1, 1], [256, 1, 1], &stream), &mut pa).unwrap();
            kernels.launch("vit_interp_pos_embd", &LaunchConfig::new([n_pos as u32, 1, 1], [256, 1, 1], &stream), &mut ia).unwrap();
        }
        stream.synchronize().unwrap();

        let mut gpu_patches = vec![0u16; n_pos * kp];
        let mut gpu_2d = vec![0u32; n_pos * 2];
        let mut gpu_pos = vec![0.0f32; n_pos * e];
        keep[o_pat].read(0, bytemuck::cast_slice_mut(&mut gpu_patches)).unwrap();
        keep[o_2d].read(0, bytemuck::cast_slice_mut(&mut gpu_2d)).unwrap();
        keep[o_h].read(0, bytemuck::cast_slice_mut(&mut gpu_pos)).unwrap();

        assert_eq!(cpu_2d, gpu_2d, "pos_2d mismatch (is_inkling={is_inkling})");
        let p_err = from_f16_bits(&cpu_patches)
            .iter()
            .zip(from_f16_bits(&gpu_patches).iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let h_err = cpu_pos.iter().zip(gpu_pos.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(p_err < 1e-3 && h_err < 1e-5, "gpu pack/pos mismatch (is_inkling={is_inkling}): p_err={p_err} h_err={h_err}");
    }
}

#[test]
#[ignore]
fn bench_real_mmproj_cuda() {
    let custom = std::env::var("VIT_BENCH_PATH").ok();
    let models: Vec<(&str, String)> = if let Some(p) = custom {
        vec![("custom", p)]
    } else {
        vec![
            ("Qwen3.5-27B", "/home/eran/work/lunatic-local/models/Qwen3.5-27B-IQ4_XS/mmproj-F16.gguf".into()),
            ("Qwen4-35B-A3B", "/home/eran/work/lunatic-local/models/Qwen4-35B-A3B-UD-IQ4_XS/mmproj-F16.gguf".into()),
            ("Inkling-2-Mini", "/home/eran/work/lunatic-local/models/Inkling-2-Mini-mmproj-F16.gguf".into()),
        ]
    };
    let sizes: &[(u32, u32)] = if std::env::var("VIT_BENCH_PATH").is_ok() {
        &[(224, 224), (448, 448), (784, 560), (1120, 840)]
    } else {
        &[(768, 768)]
    };
    for (label, path) in models {
        let p = std::path::Path::new(&path);
        if !p.exists() {
            continue;
        }
        let mut enc = cuda::VisionEncoderCuda::open(p, None).unwrap();
        for &(w, h) in sizes {
            let mut img = image::RgbImage::new(w, h);
            for (x, y, px) in img.enumerate_pixels_mut() {
                *px = image::Rgb([((x * 3 + y) & 255) as u8, ((y * 5) & 255) as u8, ((x ^ y) & 255) as u8]);
            }
            let mut png_bytes = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
            let warm = enc.encode_image_bytes(&png_bytes).unwrap();
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                best = best.min(enc.encode_image_bytes(&png_bytes).unwrap().encode_ms);
            }
            let finite = warm.embds.iter().all(|v| v.is_finite());
            let l2: f64 = warm.embds.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            eprintln!(
                "=== {label} ({w}x{h} -> {}x{} = {}t, proj={}) === warm={:.2}ms best={best:.2}ms finite={finite} l2={l2:.2}",
                warm.nx, warm.ny, warm.n_tokens, enc.cfg.proj_dim, warm.encode_ms
            );
            assert!(finite && l2 > 1.0);
        }
    }
}

#[test]
#[ignore]
fn bench_glimmer_mmproj_cuda() {
    let path = std::env::var("GLIMMER_MMPROJ")
        .unwrap_or_else(|_| "/home/eran/work/models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf".into());
    let p = std::path::Path::new(&path);
    if !p.exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let dev = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut enc = cuda::VisionEncoderCuda::open(p, Some(dev)).unwrap();
    for &(w, h) in &[(224u32, 224u32), (448, 448), (784, 560), (1120, 840)] {
        let mut img = image::RgbImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([((x * 3 + y) & 255) as u8, ((y * 5) & 255) as u8, ((x ^ y) & 255) as u8]);
        }
        let mut png_bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        let warm = enc.encode_image_bytes(&png_bytes).unwrap();
        let mut times = Vec::new();
        for _ in 0..5 {
            times.push(enc.encode_image_bytes(&png_bytes).unwrap().encode_ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[times.len() / 2];
        let l2: f64 = warm.embds.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        eprintln!(
            "Glimmer ViT {w:>4}x{h:<3} ({:>4}t): median={med:6.2}ms best={:6.2}ms l2={l2:.4}",
            warm.n_tokens, times[0]
        );
    }
}
