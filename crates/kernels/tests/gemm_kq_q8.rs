//! Muse Glimmer ViT W8A8 path: `VIT_OP_QUANT_Q8` (per-32-block int8 activations) feeding the
//! `gemm_kq_wmma` int8 WMMA kernel with Q8_0 weights (`FORMAT 0`), against a CPU reference built
//! from the GPU's own quantized activations.

use kernels::inkling::{pipe_gemm_kq, PcGemm};
use kernels::qwen4::{pipe_q4_mm_acc_grid, q4_op_push, PcQ4Mm, Q4_MM_Q8};
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use vk::{Gpu, Item};

fn nan_max(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) } }

/// GGML Q8_0 rows (32-block, F16 scale): the same layout `quantize_q8_0_rows` produces.
fn q8_0_rows(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    let nb = k / 32;
    let mut codes = vec![0u8; rows * k];
    let mut params = vec![0u16; rows * nb];
    for r in 0..rows { for b in 0..nb {
        let sb = &data[r * k + b * 32..r * k + b * 32 + 32];
        let amax = sb.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = half::f16::from_f32(amax / 127.0);
        params[r * nb + b] = d.to_bits();
        let inv = if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        for j in 0..32 { codes[r * k + b * 32 + j] = ((sb[j] * inv).round().clamp(-127.0, 127.0) as i8) as u8; }
    }}
    (codes, params)
}

#[test]
fn gemm_kq_q8_w8a8_matches_quantized_reference() {
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_rdna3 { eprintln!("skipping: no RDNA int8 WMMA"); return; }
    let dummy = gpu.alloc(16).unwrap();
    for &(m, n, k) in &[(128usize, 64usize, 512usize), (4608, 192, 1536)] {
        let wf: Vec<f32> = (0..m * k).map(|i| (((i * 7 + 3) % 251) as f32 - 125.0) * 0.02).collect();
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q8_0_rows(&wf, m, k);
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() * 2) as u64).unwrap(); gpu.write_buf(&bp, bytemuck::cast_slice(&params)).unwrap();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let pg = pipe_gemm_kq(&gpu, quant::Canonical::Q8, &bc, &bp, &ba, &bs, &by).unwrap();
        let pq_push = q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0);
        let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 0 };
        gpu.run_items(&[
            Item::Dispatch2(&pq, &pq_push, 1, n as u32, true),
            Item::Dispatch3(&pg, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, true),
        ], 2).unwrap();
        let mut qa = vec![0u8; n * k];
        let mut qs = vec![0f32; n * k / 32];
        let mut got = vec![0f32; n * m];
        gpu.read_buf(&ba, &mut qa).unwrap(); gpu.read_buf(&bs, bytemuck::cast_slice_mut(&mut qs)).unwrap();
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_rel = 0f32;
        for t in 0..n { for r in 0..m {
            let mut acc = 0f32;
            for b in 0..k / 32 {
                let d = half::f16::from_bits(params[r * (k / 32) + b]).to_f32();
                let mut blk = 0f32;
                for j in 0..32 { blk += ((codes[r * k + b * 32 + j] as i8) as f32) * ((qa[t * k + b * 32 + j] as i8) as f32); }
                acc += blk * d * qs[t * (k / 32) + b];
            }
            max_rel = nan_max(max_rel, (got[t * m + r] - acc).abs() / acc.abs().max(1.0));
        }}
        eprintln!("W8A8 {m}x{k}x{n}: max_rel vs quantized reference {max_rel:.6}");
        assert!(max_rel < 2e-2, "{m}x{k}x{n}: {max_rel}");
    }
}
