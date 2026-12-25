#![cfg(target_os = "macos")]
//! GPU-vs-CPU parity for the M5+ NAX prefill GEMM path in `qwen4_mm.metal`
//! (`LUNATIC_ENABLE_NAX=1`, Metal 4 `mpp::tensor_ops::matmul2d`), F32 and F16 outputs.
//!
//! Its own test binary: the device reads `LUNATIC_ENABLE_NAX` once, at creation. Skips on GPUs
//! without NAX (M1-M4), also under `LUNATIC_REQUIRE_GPU=1`.

use kernels::qwen4::*;
use vk::{Gpu, Item};

fn try_nax_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    // FIXME: Audit that the environment access only happens in single-threaded code.
    unsafe { std::env::set_var("LUNATIC_ENABLE_NAX", "1") };
    match Gpu::new() {
        Ok(g) if g.has_nax() && g.coopmat.supported => Some(g),
        Ok(_) => {
            eprintln!("skipping NAX parity test: GPU has no NAX");
            None
        }
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new failed: {e}");
            }
            eprintln!("skipping NAX parity test: {e}");
            None
        }
    }
}

/// `matmul2d`'s destination index is (N, M), innermost first, so the store must read the token
/// from `coords[0]` and the row from `coords[1]`. Swapped, 64x64 tiles (32x32 sub-tiles) come out
/// transposed and 32x16 tiles (16x8 sub-tiles) write into neighbouring outputs.
#[test]
fn qwen4_mm_nax_f32_and_f16_out_match_cpu() {
    let Some(gpu) = try_nax_gpu() else { return };
    let dummy = gpu.alloc(16).unwrap();
    for (bm, bn) in [(64u32, 64u32), (32, 16), (32, 8), (64, 8)] {
        for (m, n, k) in [(76usize, 8usize, 512usize), (76, 70, 512), (128, 128, 512)] {
            for (fmt, label) in [(Q4_MM_F32, "F32"), (Q4_MM_BF16, "BF16")] {
                // Weights and activations exact in F32, BF16 and F16, so the CPU sum is the reference.
                let w: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();
                let x: Vec<f32> = (0..n * k).map(|i| ((i * 29 % 61) as f32 - 30.0) / 32.0).collect();
                let codes: Vec<u8> = if fmt == Q4_MM_F32 {
                    w.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
                };
                let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
                let bc = gpu.alloc(codes.len() as u64).unwrap();
                gpu.write_buf(&bc, &codes).unwrap();
                let bp = gpu.alloc(4).unwrap();
                let bx = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
                gpu.write_buf(&bx, bytemuck::cast_slice(&x_f16)).unwrap();
                let want: Vec<f32> = (0..n * m)
                    .map(|i| {
                        let (t, r) = (i / m, i % m);
                        (0..k).map(|j| w[r * k + j] * x[t * k + j]).sum()
                    })
                    .collect();
                let scale = want.iter().fold(1.0f32, |a, v| a.max(v.abs()));
                for out_mode in [0u32, 1] {
                    // NaN-filled output: an element the kernel never writes fails the check.
                    let by = if out_mode == 0 {
                        let b = gpu.alloc((n * m * 4) as u64).unwrap();
                        gpu.write_buf(&b, bytemuck::cast_slice(&vec![f32::NAN; n * m])).unwrap();
                        b
                    } else {
                        let b = gpu.alloc((n * m * 2) as u64).unwrap();
                        gpu.write_buf(&b, bytemuck::cast_slice(&vec![half::f16::NAN.to_bits(); n * m])).unwrap();
                        b
                    };
                    // f16_acc = false: the NAX branch is compiled for F32 accumulation only.
                    let p = pipe_q4_mm_acc(&gpu, fmt, true, out_mode, bm, bn, false, &bc, &bp, &bx, &by, &dummy, &dummy).unwrap();
                    let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
                    let grid = ((m as u32).div_ceil(bm), (n as u32).div_ceil(bn));
                    gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), grid.0, grid.1, 1, false)], 1).unwrap();
                    let got: Vec<f32> = if out_mode == 0 {
                        let mut g = vec![0.0f32; n * m];
                        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut g)).unwrap();
                        g
                    } else {
                        let mut g = vec![0u16; n * m];
                        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut g)).unwrap();
                        g.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect()
                    };
                    let (worst, at) = got.iter().zip(&want).enumerate().fold((0.0f32, 0), |(e, a), (i, (g, w))| {
                        let d = if g.is_finite() { (g - w).abs() / scale } else { f32::INFINITY };
                        if d > e { (d, i) } else { (e, a) }
                    });
                    let tol = if out_mode == 0 { 1e-5 } else { 1e-3 };
                    let case = format!("{label} out_mode={out_mode} tile {bm}x{bn} {m}x{n}x{k}");
                    eprintln!("qwen4_mm_nax {case}: worst rel err {worst:.3e} at tok {} row {}", at / m, at % m);
                    assert!(worst <= tol, "qwen4_mm_nax {case}: worst rel err {worst:.3e} > {tol:.0e} at tok {} row {}", at / m, at % m);
                }
            }
        }
    }

    // Also verify OUT_MODE=2 (HC_UP_MIX NAX) and OUT_MODE=3 (Fused per-WG greedy argmax NAX at BN=8):
    {
        use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE};
        let (m, n, k) = (133usize, 8usize, 512usize);
        let w: Vec<f32> = (0..m * k).map(|i| ((i * 41 % 103) as f32 - 51.0) / 64.0).collect();
        let x: Vec<f32> = (0..n * k).map(|i| ((i * 23 % 59) as f32 - 29.0) / 32.0).collect();
        let codes: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let bc = gpu.alloc(codes.len() as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(4).unwrap();
        let bx = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx, bytemuck::cast_slice(&x_f16)).unwrap();

        let n_tgs = (m as u32).div_ceil(64);
        let b_part = gpu.alloc((n * (n_tgs as usize) * 8) as u64).unwrap();
        let b_arg = gpu.alloc((n * 4) as u64).unwrap();
        let p_am = pipe_q4_mm_acc(&gpu, Q4_MM_BF16, true, 3, 64, 8, false, &bc, &bp, &bx, &b_part, &dummy, &dummy).unwrap();
        let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &b_part, &dummy, &dummy, &b_part, &b_arg, &dummy).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, n_tgs, (n as u32) * n_tgs, 0, 0, 0, 0.0, 0.0);
        gpu.run_items(
            &[
                Item::Dispatch2(&p_am, bytemuck::bytes_of(&pc), n_tgs, 1, false),
                Item::Dispatch2(&p_red, &push_red, 1, n as u32, true),
            ],
            1,
        )
        .unwrap();
        let mut got_arg = vec![0u32; n];
        gpu.read_buf(&b_arg, bytemuck::cast_slice_mut(&mut got_arg)).unwrap();
        for tok in 0..n {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for r in 0..m {
                let s: f32 = (0..k).map(|j| w[r * k + j] * x[tok * k + j]).sum();
                if s > best_v { best_v = s; best_i = r; }
            }
            assert_eq!(got_arg[tok] as usize, best_i, "NAX OUT_MODE=3 argmax mismatch at tok={tok}");
        }

        // OUT_MODE=2 (HC_UP_MIX): n_embd=128, hc=4, N=16, K=256
        let (n_embd, hc, n_hc, k_hc) = (128usize, 4usize, 16usize, 256usize);
        let w_hc: Vec<f32> = (0..(hc * n_embd * k_hc)).map(|i| ((i * 19 % 67) as f32 - 33.0) / 128.0).collect();
        let x_hc: Vec<f32> = (0..(n_hc * k_hc)).map(|i| ((i * 31 % 71) as f32 - 35.0) / 64.0).collect();
        let xn_hc: Vec<f32> = (0..(n_hc * hc * n_embd)).map(|i| ((i * 13 % 53) as f32 - 26.0) / 16.0).collect();
        let c_hc: Vec<u8> = w_hc.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let xf_hc: Vec<u16> = x_hc.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let xnf_hc: Vec<u16> = xn_hc.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let bc_h = gpu.alloc(c_hc.len() as u64).unwrap();
        gpu.write_buf(&bc_h, &c_hc).unwrap();
        let bx_h = gpu.alloc((xf_hc.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx_h, bytemuck::cast_slice(&xf_hc)).unwrap();
        let bxn_h = gpu.alloc((xnf_hc.len() * 2) as u64).unwrap();
        gpu.write_buf(&bxn_h, bytemuck::cast_slice(&xnf_hc)).unwrap();
        let by_f32 = gpu.alloc((n_hc * n_embd * 4) as u64).unwrap();
        let by_f16 = gpu.alloc((n_hc * n_embd * 2) as u64).unwrap();
        let p_hc = pipe_q4_mm_acc(&gpu, Q4_MM_BF16, true, 2, 64, 64, false, &bc_h, &bp, &bx_h, &by_f32, &bxn_h, &by_f16).unwrap();
        let pc_hc = PcQ4Mm { m: n_embd as u32, n: n_hc as u32, k: k_hc as u32, split_k: 1, hc: hc as u32 };
        gpu.run_items(&[Item::Dispatch3(&p_hc, bytemuck::bytes_of(&pc_hc), (n_embd as u32) / 64, 1, 1, false)], 1).unwrap();
        let mut got_hc = vec![0.0f32; n_hc * n_embd];
        gpu.read_buf(&by_f32, bytemuck::cast_slice_mut(&mut got_hc)).unwrap();
        for tok in 0..n_hc {
            for r in 0..n_embd {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let g: f32 = (0..k_hc).map(|j| w_hc[(s * n_embd + r) * k_hc + j] * x_hc[tok * k_hc + j]).sum();
                    let xv = half::f16::from_f32(xn_hc[(tok * hc + s) * n_embd + r]).to_f32();
                    acc += xv / (1.0 + (-g).exp());
                }
                let want = acc / (hc as f32);
                assert!((got_hc[tok * n_embd + r] - want).abs() < 2e-3, "NAX HC_UP_MIX mismatch tok={tok} row={r}");
            }
        }
    }
}
