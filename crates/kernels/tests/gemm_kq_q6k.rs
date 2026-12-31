//! Intel Xe XMX prefill GEMM for Q6_K weights (`gemm_kq_q6k_xmx.comp`): masked-activation
//! per-16-sub-block mma vs the dp4a `gemm_kq` path, correctness + Hy-MT3 `ffn_down` shapes.

use kernels::inkling::{pipe_gemm_kq_dp4a, pipe_gemm_kq_q6k_xmx, PcGemm};
use kernels::qwen4::q4_op_push;
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use vk::{Gpu, Item};

/// Random Q6_K-style codes (CB=192 bytes/256-block) and params (PB=18: 16 int8 scales + f16 d).
fn q6k_random(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 256;
    let mut codes = vec![0u8; rows * nb * 192];
    let mut params = vec![0u8; rows * nb * 18 + 4];
    let mut st = seed | 1;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for c in codes.iter_mut() {
        *c = (next() & 0xFF) as u8;
    }
    for b in 0..rows * nb {
        let pb = &mut params[b * 18..(b + 1) * 18];
        for j in 0..16 {
            pb[j] = (((next() % 61) as i32) - 30) as i8 as u8;
        }
        let d = half::f16::from_f32(0.02 + (next() % 50) as f32 * 0.001);
        pb[16..18].copy_from_slice(&d.to_bits().to_le_bytes());
    }
    (codes, params)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn q6k_xmx_matches_dp4a_gemm() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        return;
    }
    for &(m, k, n) in &[(256usize, 1024usize, 64usize), (256, 1024, 160), (512, 512, 96)] {
        let (codes, params) = q6k_random(m, k, 0x1234);
        let bc = gpu.alloc(codes.len() as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by_d = gpu.alloc((n * m * 4) as u64).unwrap();
        let by_x = gpu.alloc((n * m * 4) as u64).unwrap();
        let by_t = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let p_dp = pipe_gemm_kq_dp4a(&gpu, quant::Canonical::Q6K, &bc, &bp, &ba, &bs, &by_d).unwrap();
        let p_x64 = pipe_gemm_kq_q6k_xmx(&gpu, &bc, &bp, &ba, &bs, &by_x, false).unwrap();
        let p_x128 = pipe_gemm_kq_q6k_xmx(&gpu, &bc, &bp, &ba, &bs, &by_t, true).unwrap();
        let nr = (m as u32).div_ceil(64);
        let run = |p: &vk::Pipe, out: &vk::Buf, tile: u32| {
            let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
            let cmd = gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), (n as u32).div_ceil(tile), nr, 1, true)]).unwrap();
            gpu.submit_recorded(&cmd).unwrap();
            let mut v = vec![0f32; n * m];
            gpu.read_buf(out, bytemuck::cast_slice_mut(&mut v)).unwrap();
            v
        };
        let d = run(&p_dp, &by_d, 64);
        let x64 = run(&p_x64, &by_x, 64);
        let x128 = run(&p_x128, &by_t, 128);
        let scale = d.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-6);
        let e64 = max_abs(&d, &x64) / scale;
        let e128 = max_abs(&d, &x128) / scale;
        assert!(e64 < 2e-5, "xmx t64 vs dp4a rel diff {e64} at m={m} k={k} n={n}");
        assert!(e128 < 2e-5, "xmx t128 vs dp4a rel diff {e128} at m={m} k={k} n={n}");
    }
}

/// Q6_K prefill GEMM A/B on Intel Xe: dp4a `gemm_kq` vs the XMX masked-activation kernel
/// (t64 / t128), token-tile-major grid, Hy-MT3 `ffn_down` (`2048×6144`) and `gate/up` (`6144×2048`).
#[test]
#[ignore]
fn gemm_kq_q6k_xmx_vs_dp4a_bench() {
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let iters = 5u32;
    for &(m, k, n) in &[
        (2048usize, 6144usize, 512usize),
        (2048, 6144, 256),
        (2048, 6144, 96),
        (6144, 2048, 512),
        (6144, 2048, 256),
    ] {
        let (codes, params) = q6k_random(m, k, 0xBEEF);
        let bc = gpu.alloc(codes.len() as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let p_dp = pipe_gemm_kq_dp4a(&gpu, quant::Canonical::Q6K, &bc, &bp, &ba, &bs, &by).unwrap();
        let p_x64 = pipe_gemm_kq_q6k_xmx(&gpu, &bc, &bp, &ba, &bs, &by, false).unwrap();
        let p_x128 = pipe_gemm_kq_q6k_xmx(&gpu, &bc, &bp, &ba, &bs, &by, true).unwrap();
        let nr = (m as u32).div_ceil(64);
        let mut run = |p: &vk::Pipe, tile: u32| -> (f64, Vec<f32>) {
            let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
            let cmd = gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), (n as u32).div_ceil(tile), nr, 1, true)]).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            let secs = t.elapsed().as_secs_f64() / iters as f64;
            let mut out = vec![0f32; n * m];
            gpu.submit_recorded(&cmd).unwrap();
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut out)).unwrap();
            (secs, out)
        };
        let (sd_a, a) = run(&p_dp, 64);
        let (s64_a, b) = run(&p_x64, 64);
        let (s128_a, c) = run(&p_x128, 128);
        let (sd_b, _) = run(&p_dp, 64);
        let (s64_b, _) = run(&p_x64, 64);
        let (s128_b, _) = run(&p_x128, 128);
        let scale = a.iter().fold(0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
        let e64 = max_abs(&a, &b) / scale;
        let e128 = max_abs(&a, &c) / scale;
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let sd = (sd_a + sd_b) / 2.0;
        let s64 = (s64_a + s64_b) / 2.0;
        let s128 = (s128_a + s128_b) / 2.0;
        eprintln!(
            "Q6_K {m:4}x{k:4}x{n:3}: dp4a {:.2} ms ({:.2} TF/s) | xmx64 {:.2} ms ({:.2} TF/s; {:.2}x) | xmx128 {:.2} ms ({:.2} TF/s; {:.2}x) | rel d64={e64:.1e} d128={e128:.1e}",
            sd * 1e3, flops / sd / 1e12, s64 * 1e3, flops / s64 / 1e12, sd / s64,
            s128 * 1e3, flops / s128 / 1e12, sd / s128
        );
    }
}
