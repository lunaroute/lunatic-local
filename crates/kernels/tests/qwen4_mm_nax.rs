#![cfg(target_os = "macos")]
//! GPU-vs-CPU parity for the M5+ NAX prefill/verify GEMM paths in `qwen4_mm.metal` and
//! `qwen4_moe_mm.metal` (`LUNATIC_ENABLE_NAX=force`, Metal 4 `mpp::tensor_ops::matmul2d`).
//!
//! Its own test binary: the device reads `LUNATIC_ENABLE_NAX` once, at creation. Forces the NAX
//! shader path on Apple8+ macOS 26+ (M2–M6+) so NAX MSL regressions are caught without M5 hardware;
//! skips on macOS 15, M1 (no bfloat), or paravirtualized GPUs.

use kernels::qwen4::*;
use vk::{Gpu, Item};

fn try_nax_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    // FIXME: Audit that the environment access only happens in single-threaded code.
    if std::env::var_os("LUNATIC_ENABLE_NAX").is_none() {
        unsafe { std::env::set_var("LUNATIC_ENABLE_NAX", "force") };
    }
    match Gpu::new() {
        Ok(g) if g.has_nax() && g.coopmat.supported => Some(g),
        Ok(_) => {
            eprintln!("skipping NAX parity test: GPU lacks Metal 4 MPP/NAX");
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

    // Verify `pipe_q4_mm_q8` (`X_F16=2`, Q8_0 activations) across Q8_0, Q4_K, Q6_K, IQ4_XS on NAX tiles (32x8 WG=64, 64x8 WG=128)
    for (fmt, canon) in [
        (Q4_MM_Q8, quant::Canonical::Q8),
        (Q4_MM_Q4K, quant::Canonical::Q4K),
        (Q4_MM_Q6K, quant::Canonical::Q6K),
        (Q4_MM_IQ4XS, quant::Canonical::Iq4Xs),
    ] {
        let (m, n, k) = (96usize, 8usize, 512usize);
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = m * (k / be);
        let mut raw = vec![0u8; nb * bb];
        let mut s = 0x1234_5678_9abc_def1u64 ^ (fmt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for chunk in raw.chunks_exact_mut(8) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            chunk.copy_from_slice(&s.to_le_bytes());
        }
        // Keep FP16 scales finite and moderate in Q8/Q4K/Q6K/IQ4XS blocks.
        let d_bits = half::f16::from_f32(0.01).to_le_bytes();
        for b in 0..nb {
            let off = b * bb;
            match canon {
                quant::Canonical::Q8 => raw[off..off + 2].copy_from_slice(&d_bits),
                quant::Canonical::Q4K => {
                    raw[off..off + 2].copy_from_slice(&d_bits);
                    raw[off + 2..off + 4].copy_from_slice(&d_bits);
                }
                quant::Canonical::Q6K => raw[off + 208..off + 210].copy_from_slice(&d_bits),
                quant::Canonical::Iq4Xs => raw[off..off + 2].copy_from_slice(&d_bits),
                _ => {}
            }
        }
        let mut codes = Vec::new();
        let mut params = Vec::new();
        for blk in raw.chunks_exact(bb) {
            for &(st_id, st, ln) in quant::segments(canon) {
                let seg = &blk[st as usize..(st + ln) as usize];
                if st_id == quant::STREAM_CODES { codes.extend_from_slice(seg); } else { params.extend_from_slice(seg); }
            }
        }
        let mut w_f32 = vec![0.0f32; m * k];
        let row_bytes = (k / be) * bb;
        for r in 0..m {
            quant::dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut w_f32[r * k..(r + 1) * k]);
        }
        let x: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017).sin() * 0.8).collect();
        let mut x_q8 = vec![0i8; n * k];
        let mut x_sa = vec![0.0f32; n * (k / 32)];
        for blk in 0..(n * (k / 32)) {
            let slice = &x[blk * 32..(blk + 1) * 32];
            let amax = slice.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let sc = amax / 127.0;
            x_sa[blk] = sc;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for j in 0..32 {
                x_q8[blk * 32 + j] = (slice[j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len().next_multiple_of(4).max(4) as u64).unwrap();
        let mut pad = params.clone();
        pad.resize(pad.len().next_multiple_of(4).max(4), 0);
        gpu.write_buf(&bp, &pad).unwrap();
        let bq8 = gpu.alloc(x_q8.len() as u64).unwrap();
        gpu.write_buf(&bq8, bytemuck::cast_slice(&x_q8)).unwrap();
        let bsa = gpu.alloc((x_sa.len() * 4) as u64).unwrap();
        gpu.write_buf(&bsa, bytemuck::cast_slice(&x_sa)).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        for bm in [32u32, 64] {
            let p = pipe_q4_mm_q8(&gpu, fmt, 0, bm, 8, &bc, &bp, &bq8, &by, &dummy, &bsa).unwrap();
            let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
            gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), 1, 1, false)], 1).unwrap();
            let mut got = vec![0.0f32; n * m];
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut got)).unwrap();
            let mut max_l1_rel = 0.0f32;
            for t in 0..n {
                for r in 0..m {
                    let mut ref_v = 0.0f32;
                    let mut l1 = 0.0f32;
                    for j in 0..k {
                        let xv = (x_q8[t * k + j] as f32) * x_sa[t * (k / 32) + j / 32];
                        let pv = w_f32[r * k + j] * xv;
                        ref_v += pv;
                        l1 += pv.abs();
                    }
                    max_l1_rel = max_l1_rel.max((got[t * m + r] - ref_v).abs() / l1.max(1.0));
                }
            }
            eprintln!("qwen4_mm_nax pipe_q4_mm_q8 {canon:?} {bm}x8: max_l1_rel={max_l1_rel:.6}");
            assert!(max_l1_rel < 2e-3, "qwen4_mm_nax pipe_q4_mm_q8 {canon:?} {bm}x8 failed: max_l1_rel={max_l1_rel}");
        }
    }

    // Execution parity for `gemv_q8.metal` NAX (`pipe_q8_m_mma`, M=4 and M=8, mode=0).
    {
        let (m, k) = (256usize, 256usize);
        let nb = k / 32;
        let mut w_q8 = vec![0i8; m * k];
        let mut w_d = vec![0u16; m * nb];
        for r in 0..m {
            for b in 0..nb {
                let sc = 0.02f32 + ((r * 13 + b * 7) % 19) as f32 * 0.005;
                w_d[r * nb + b] = half::f16::from_f32(sc).to_bits();
                for j in 0..32 {
                    w_q8[r * k + b * 32 + j] = (((r * 31 + b * 17 + j * 11) % 21) as i8) - 10;
                }
            }
        }
        let bw_c = gpu.alloc(w_q8.len() as u64).unwrap();
        gpu.write_buf(&bw_c, bytemuck::cast_slice(&w_q8)).unwrap();
        let bw_p = gpu.alloc((w_d.len() * 2) as u64).unwrap();
        gpu.write_buf(&bw_p, bytemuck::cast_slice(&w_d)).unwrap();
        for batch in [4u32, 8u32] {
            let n = batch as usize;
            let mut x_q8 = vec![0i8; n * k];
            let mut x_sa = vec![0.0f32; n * nb];
            for t in 0..n {
                for b in 0..nb {
                    x_sa[t * nb + b] = 0.01f32 + ((t * 5 + b * 3) % 11) as f32 * 0.004;
                    for j in 0..32 {
                        x_q8[t * k + b * 32 + j] = (((t * 19 + b * 13 + j * 7) % 17) as i8) - 8;
                    }
                }
            }
            let bx_c = gpu.alloc(x_q8.len() as u64).unwrap();
            gpu.write_buf(&bx_c, bytemuck::cast_slice(&x_q8)).unwrap();
            let bx_s = gpu.alloc((x_sa.len() * 4) as u64).unwrap();
            gpu.write_buf(&bx_s, bytemuck::cast_slice(&x_sa)).unwrap();
            let by = gpu.alloc((n * m * 4) as u64).unwrap();
            let p = pipe_q8_m_mma(&gpu, batch, &bw_c, &bw_p, &bx_c, &bx_s, &by).unwrap();
            let pc = kernels::inkling::PcQ8 { n_rows: m as u32, n_blocks: nb as u32, mode: 0 };
            gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), 1, 1, false)], 1).unwrap();
            let mut got = vec![0.0f32; n * m];
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut got)).unwrap();
            let mut max_l1_rel = 0.0f32;
            for t in 0..n {
                for r in 0..m {
                    let (mut ref_v, mut l1) = (0.0f32, 0.0f32);
                    for b in 0..nb {
                        let d = half::f16::from_bits(w_d[r * nb + b]).to_f32();
                        let sa = x_sa[t * nb + b];
                        for j in 0..32 {
                            let pv = (w_q8[r * k + b * 32 + j] as f32 * d) * (x_q8[t * k + b * 32 + j] as f32 * sa);
                            ref_v += pv;
                            l1 += pv.abs();
                        }
                    }
                    max_l1_rel = max_l1_rel.max((got[t * m + r] - ref_v).abs() / l1.max(1.0));
                }
            }
            eprintln!("qwen4_mm_nax pipe_q8_m_mma M={batch}: max_l1_rel={max_l1_rel:.6}");
            assert!(max_l1_rel < 2e-3, "pipe_q8_m_mma M={batch} NAX failed: max_l1_rel={max_l1_rel}");
        }
    }

    // Compile-verify `qwen4_moe_mm` NAX (`BN=8`) and `Q4_MOE_USE_SG1` (`MODE=2,4`, `BN=32,64`).
    for (mode, bn) in [(0u32, 8u32), (1, 8), (3, 8), (2, 32), (2, 64)] {
        pipe_q4_moe_mm(&gpu, mode, Q4_MOE_Q8, bn, mode == 0, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    }
    for bn in [32u32, 64] {
        pipe_q4_moe_gate_up_strided(&gpu, Q4_MOE_Q8, bn, 0, 0, false, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    }
}

/// On-demand M5 A/B micro-benchmark for Qwen4 `qwen4_mm` shapes (run once with `LUNATIC_ENABLE_NAX=1`
/// and once with `LUNATIC_ENABLE_NAX=0` on M5/M5 Ultra).
#[test]
#[ignore]
fn bench_qwen4_mm_nax_shapes() {
    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return,
    };
    let cases: &[(&str, u32, u32, u32, u32, usize, usize, usize)] = &[
        ("dense_64x64_iq4xs_n512", Q4_MM_IQ4XS, 0, 64, 64, 8192, 512, 2048),
        ("dense_64x64_q8_n512", Q4_MM_Q8, 0, 64, 64, 8192, 512, 2048),
        ("hc_up_64x64_q6k_n512", Q4_MM_Q6K, 2, 64, 64, 2048, 512, 256),
        ("verify_32x8_q6k_n8", Q4_MM_Q6K, 0, 32, 8, 2048, 8, 2048),
        ("verify_64x8_q6k_n8", Q4_MM_Q6K, 0, 64, 8, 8192, 8, 2048),
        ("argmax_64x8_q6k_n8", Q4_MM_Q6K, 3, 64, 8, 32768, 8, 2048),
    ];
    eprintln!("device={} has_nax={} has_mpp_matmul={}", gpu.device_name(), gpu.has_nax(), gpu.has_mpp_matmul());
    for &(label, fmt, out_mode, bm, bn, m, n, k) in cases {
        let rows = if out_mode == 2 { m * 4 } else { m };
        let bc = gpu.alloc((rows * k).max(64) as u64).unwrap();
        let bp = gpu.alloc((rows * (k / 32) * 4).max(64) as u64).unwrap();
        let bx = gpu.alloc((n * k * 2).max(64) as u64).unwrap();
        let by = gpu.alloc((n * m * 4).max(64) as u64).unwrap();
        let baux = gpu.alloc((n * rows * 2).max(64) as u64).unwrap();
        let p = pipe_q4_mm_acc(&gpu, fmt, true, out_mode, bm, bn, false, &bc, &bp, &bx, &by, &baux, &baux).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: if out_mode == 2 { 4 } else { 1 } };
        let gx = (m as u32).div_ceil(bm);
        let gy = (n as u32).div_ceil(bn);
        let it = [Item::Dispatch3(&p, bytemuck::bytes_of(&pc), gx, gy, 1, false)];
        for _ in 0..3 {
            gpu.run_items(&it, 1).unwrap();
        }
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            gpu.run_items(&it, 1).unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let flops = 2.0 * (rows as f64) * (n as f64) * (k as f64);
        eprintln!("  {label:28}: {:8.1} us  ({:6.1} GFLOPS/s)", us, flops / (us * 1e3));
    }
}
