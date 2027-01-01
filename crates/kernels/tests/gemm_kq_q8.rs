//! Muse Glimmer ViT W8A8 path: `VIT_OP_QUANT_Q8` (per-32-block int8 activations) feeding the
//! `gemm_kq_wmma` int8 WMMA kernel with Q8_0 weights (`FORMAT 0`), against a CPU reference built
//! from the GPU's own quantized activations.

use kernels::inkling::{pipe_gemm_kq, PcGemm};
use kernels::qwen4::{pipe_q4_mm_acc_grid, q4_op_push, PcQ4Mm, Q4_MM_F16, Q4_MM_Q8};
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
    if !(gpu.coop_mat_i8_rdna3 || gpu.coop_mat_i8_xmx) { eprintln!("skipping: no int8 cooperative matrix (RDNA WMMA / Intel XMX)"); return; }
    let dummy = gpu.alloc(16).unwrap();
    for &(m, n, k) in &[(128usize, 64usize, 512usize), (4608, 192, 1536), (6144, 1200, 1536)] {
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

/// IQ4_XS rows in `.qsc` sidecar streams: codes per 256-block = 128 B (16 B/sub-block, byte j low
/// nibble = weight j, high nibble = weight j+16), params = 8 B `f16 d | u16 scales_h | u32 scales_l`.
fn iq4xs_rows(rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 256;
    let mut codes = vec![0u8; rows * nb * 128];
    let mut params = vec![0u8; rows * nb * 8];
    let mut seed = 0x1234_5678u32;
    let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
    for r in 0..rows { for b in 0..nb {
        let p = (r * nb + b) * 8;
        let d = half::f16::from_f32(0.005 + (next() % 100) as f32 * 0.0001);
        let scales_h: u16 = (next() & 0xFFFF) as u16;
        let scales_l: u32 = next();
        params[p..p + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        params[p + 2..p + 4].copy_from_slice(&scales_h.to_le_bytes());
        params[p + 4..p + 8].copy_from_slice(&scales_l.to_le_bytes());
        let c = (r * nb + b) * 128;
        for j in 0..128 { codes[c + j] = (next() >> 8) as u8; }
    }}
    (codes, params)
}

fn iq4xs_dequant_row(codes: &[u8], params: &[u8], r: usize, k: usize) -> Vec<f32> {
    let nb = k / 256;
    let mut y = vec![0f32; k];
    for b in 0..nb {
        let p = (r * nb + b) * 8;
        let d = half::f16::from_bits(u16::from_le_bytes([params[p], params[p + 1]])).to_f32();
        let scales_h = u16::from_le_bytes([params[p + 2], params[p + 3]]);
        let c = (r * nb + b) * 128;
        for ib in 0..8 {
            let sl = &params[p + 4..p + 8];
            let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32 | (((scales_h >> (2 * ib)) & 3) as u32) << 4;
            let dl = d * (ls as f32 - 32.0);
            for j in 0..16 {
                let v = codes[c + ib * 16 + j];
                y[b * 256 + ib * 32 + j] = dl * quant::ggml_tables::KVALUES_IQ4NL[(v & 0xF) as usize] as f32;
                y[b * 256 + ib * 32 + j + 16] = dl * quant::ggml_tables::KVALUES_IQ4NL[(v >> 4) as usize] as f32;
            }
        }
    }
    y
}

#[test]
fn gemm_kq_iq4xs_w8a8_matches_quantized_reference() {
    let Ok(gpu) = Gpu::new() else { return };
    if !(gpu.coop_mat_i8_rdna3 || gpu.coop_mat_i8_xmx) { eprintln!("skipping: no int8 cooperative matrix (RDNA WMMA / Intel XMX)"); return; }
    let dummy = gpu.alloc(16).unwrap();
    for &(m, n, k) in &[(128usize, 64usize, 512usize), (256, 128, 1024)] {
        let (codes, params) = iq4xs_rows(m, k);
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let pg = pipe_gemm_kq(&gpu, quant::Canonical::Iq4Xs, &bc, &bp, &ba, &bs, &by).unwrap();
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
        let deq: Vec<Vec<f32>> = (0..m).map(|r| iq4xs_dequant_row(&codes, &params, r, k)).collect();
        let mut max_abs = 0f32; let mut max_rel = 0f32;
        for t in 0..n { for r in 0..m {
            let mut acc = 0f32;
            for j in 0..k { acc += deq[r][j] * (qa[t * k + j] as i8) as f32 * qs[t * (k / 32) + j / 32]; }
            max_abs = nan_max(max_abs, (got[t * m + r] - acc).abs());
            max_rel = nan_max(max_rel, (got[t * m + r] - acc).abs() / acc.abs().max(1.0));
        }}
        eprintln!("IQ4_XS W8A8 {m}x{k}x{n}: max_abs {max_abs:.5} max_rel {max_rel:.6}");
        assert!(max_rel < 2e-2, "{m}x{k}x{n}: max_rel {max_rel}");
    }
}

/// XMX int8 Q8_0 GEMM (`gemm_kq_xmx.comp`) vs the F16 XMX GEMM (`qwen4_mm`) at Glimmer / ViT shapes,
/// same weights (Q8_0 codes vs their F16 source), same activations (`VIT_OP_QUANT_Q8` int8 vs F16).
/// Ignored: allocates up to ~90 MB per shape and runs 20 iterations each.
#[test]
#[ignore]
fn gemm_kq_xmx_q8_vs_f16_bench() {
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let dummy = gpu.alloc(16).unwrap();
    let iters = 20u32;
    for &(m, k, n) in &[(6144usize, 1536usize, 512usize), (6144, 1536, 2048), (1536, 6144, 512), (8960, 1536, 512)] {
        let wf: Vec<f32> = (0..m * k).map(|i| (((i * 7 + 3) % 251) as f32 - 125.0) * 0.02).collect();
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q8_0_rows(&wf, m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() * 2) as u64).unwrap();
        gpu.write_buf(&bp, bytemuck::cast_slice(&params)).unwrap();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let pg = pipe_gemm_kq(&gpu, quant::Canonical::Q8, &bc, &bp, &ba, &bs, &by).unwrap();
        let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 0 };
        let cmd = gpu.record_items(&[Item::Dispatch3(&pg, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, true)]).unwrap();
        for _ in 0..3 { gpu.submit_recorded(&cmd).unwrap(); }
        let mut tmp = vec![0f32; n * m];
        let t = Instant::now();
        for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut tmp)).unwrap();
        let secs = t.elapsed().as_secs_f64() / iters as f64;
        // F16 comparison at the same shape.
        let w16: Vec<u16> = wf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bw16 = gpu.alloc((w16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bw16, bytemuck::cast_slice(&w16)).unwrap();
        let bf16 = gpu.alloc((n * m * 4) as u64).unwrap();
        let pf = pipe_q4_mm_acc_grid(&gpu, Q4_MM_F16, true, 0, 128, 128, false, false, &bw16, &dummy, &bx16, &bf16, &dummy, &dummy).unwrap();
        let pcf = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        let cmdf = gpu.record_items(&[Item::Dispatch3(&pf, bytemuck::bytes_of(&pcf), (m as u32).div_ceil(128), (n as u32).div_ceil(128), 1, true)]).unwrap();
        for _ in 0..3 { gpu.submit_recorded(&cmdf).unwrap(); }
        let mut tmpf = vec![0f32; n * m];
        let t = Instant::now();
        for _ in 0..iters { gpu.submit_recorded(&cmdf).unwrap(); }
        gpu.read_buf(&bf16, bytemuck::cast_slice_mut(&mut tmpf)).unwrap();
        let secs_f16 = t.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        eprintln!(
            "XMX int8 Q8_0 {m:5}x{k:5}x{n:5}: {:.2} ms ({:.2} TFLOP/s) | F16 {:.2} ms ({:.2} TFLOP/s) | ratio {:.2}x",
            secs * 1e3, flops / secs / 1e12, secs_f16 * 1e3, flops / secs_f16 / 1e12, secs_f16 / secs
        );
    }
}

/// Q4_K rows in `.qsc` sidecar streams: codes per 256-block = 128 B (4-bit nibbles), params = 16 B
/// `f16 d | f16 dmin | 12 B get_scale_min_k4 scales/mins`.
fn q4k_rows(rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 256;
    let mut codes = vec![0u8; rows * nb * 128];
    let mut params = vec![0u8; rows * nb * 16];
    let mut seed = 0x9E37_79B9u32;
    let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
    for r in 0..rows { for b in 0..nb {
        let p = (r * nb + b) * 16;
        params[p..p + 2].copy_from_slice(&half::f16::from_f32(0.01 + (next() % 50) as f32 * 0.0002).to_bits().to_le_bytes());
        params[p + 2..p + 4].copy_from_slice(&half::f16::from_f32(0.012 + (next() % 50) as f32 * 0.0002).to_bits().to_le_bytes());
        for j in 4..16 { params[p + j] = (next() >> 8) as u8; }
        let c = (r * nb + b) * 128;
        for j in 0..128 { codes[c + j] = (next() >> 9) as u8; }
    }}
    (codes, params)
}

/// `gemm_kq_xmx.comp` Q4_K (FORMAT 5) vs the dp4a `gemm_kq.comp` kernel at Glimmer shapes on an
/// Intel XMX device. Ignored: allocates up to ~90 MB per shape and runs 20 iterations each.
#[test]
#[ignore]
fn gemm_kq_xmx_q4k_vs_dp4a_bench() {
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let dummy = gpu.alloc(16).unwrap();
    let iters = 20u32;
    for &(m, k, n) in &[(6144usize, 1536usize, 512usize), (6144, 1536, 2048), (1536, 6144, 512), (8960, 1536, 512)] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q4k_rows(m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 0 };
        let px = pipe_gemm_kq(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by).unwrap();
        let pd = kernels::inkling::pipe_gemm_kq_dp4a(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by).unwrap();
        let cmdx = gpu.record_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, true)]).unwrap();
        let cmdd = gpu.record_items(&[Item::Dispatch3(&pd, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, true)]).unwrap();
        let mut tmp = vec![0f32; n * m];
        for _ in 0..3 { gpu.submit_recorded(&cmdx).unwrap(); }
        let t = Instant::now();
        for _ in 0..iters { gpu.submit_recorded(&cmdx).unwrap(); }
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut tmp)).unwrap();
        let secs_x = t.elapsed().as_secs_f64() / iters as f64;
        for _ in 0..3 { gpu.submit_recorded(&cmdd).unwrap(); }
        let t = Instant::now();
        for _ in 0..iters { gpu.submit_recorded(&cmdd).unwrap(); }
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut tmp)).unwrap();
        let secs_d = t.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        eprintln!(
            "Q4_K {m:5}x{k:5}x{n:5}: XMX {:.2} ms ({:.2} TFLOP/s) | dp4a {:.2} ms ({:.2} TFLOP/s) | ratio {:.2}x",
            secs_x * 1e3, flops / secs_x / 1e12, secs_d * 1e3, flops / secs_d / 1e12, secs_d / secs_x
        );
    }
}

/// Prefill grid order A/B on `gemm_kq_xmx` Q4_K at Glimmer's prefill shapes: row-major
/// (`swap = 0`) streams every weight row once per 64-token tile; token-tile-major (`swap = 1`,
/// pushed as `PcGemm.pad = 1` with the grid dims swapped) keeps one 64-row weight tile in L2.
/// Ignored: allocates up to ~120 MB per shape.
#[test]
#[ignore]
fn gemm_kq_xmx_q4k_swap_bench() {
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let iters = 10u32;
    for &(m, k, n) in &[(4096usize, 6656usize, 256usize), (19968, 6656, 256), (6656, 19968, 256), (19968, 6656, 512)] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q4k_rows(m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let px = pipe_gemm_kq(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by).unwrap();
        let nx = (m as u32).div_ceil(64);
        let nt = (n as u32).div_ceil(64);
        let mut time = |swap: u32, gx: u32, gy: u32| -> f64 {
            let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: swap };
            let cmd = gpu.record_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc), gx, gy, 1, true)]).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            t.elapsed().as_secs_f64() / iters as f64
        };
        let s0 = time(0, nx, nt);
        let s1 = time(1, nt, nx);
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        eprintln!(
            "Q4_K {m:5}x{k:5}x{n:3}: rows-major {:.2} ms ({:.2} TF/s) | token-major {:.2} ms ({:.2} TF/s) | {:.2}x",
            s0 * 1e3, flops / s0 / 1e12, s1 * 1e3, flops / s1 / 1e12, s0 / s1
        );
        // Same arithmetic either way: the two grids must agree bit-for-bit.
        let mut a = vec![0f32; n * m];
        let mut b = vec![0f32; n * m];
        let pc0 = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 0 };
        let pc1 = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
        let c0 = gpu.record_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc0), nx, nt, 1, true)]).unwrap();
        let c1 = gpu.record_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc1), nt, nx, 1, true)]).unwrap();
        gpu.submit_recorded(&c0).unwrap();
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut a)).unwrap();
        gpu.submit_recorded(&c1).unwrap();
        gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut b)).unwrap();
        assert!(a == b, "swap grid changed the output at m={m} k={k} n={n}");
    }
}

/// Regression check across all `pipe_gemm_kq` backends (RDNA WMMA, Intel XMX, dp4a):
/// `PcGemm.pad = 1` with swapped `(nt, nx)` grid must produce bit-identical output to `pad = 0`
/// on a non-square tile grid (`nx != nt`).
#[test]
fn gemm_kq_swap_grid_bit_identical() {
    let Ok(gpu) = Gpu::new() else { return };
    let (m, k, n) = (256usize, 256usize, 128usize); // nx = 4, nt = 2
    let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
    let (codes, params) = q4k_rows(m, k);
    let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
    gpu.write_buf(&bc, &codes).unwrap();
    let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
    gpu.write_buf(&bp, &params).unwrap();
    let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
    let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
    gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
    let ba = gpu.alloc((n * k) as u64).unwrap();
    let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
    let by = gpu.alloc((n * m * 4) as u64).unwrap();
    let dummy = gpu.alloc(16).unwrap();
    let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
    let px = pipe_gemm_kq(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by).unwrap();
    let nx = (m as u32).div_ceil(64);
    let nt = (n as u32).div_ceil(64);
    let mut a = vec![0f32; n * m];
    let mut b = vec![0f32; n * m];
    let pc0 = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 0 };
    let pc1 = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
    gpu.run_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc0), nx, nt, 1, true)], 1).unwrap();
    gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut a)).unwrap();
    gpu.run_items(&[Item::Dispatch3(&px, bytemuck::bytes_of(&pc1), nt, nx, 1, true)], 1).unwrap();
    gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut b)).unwrap();
    assert_eq!(a, b, "pipe_gemm_kq swap=1 grid must be bit-identical to swap=0 on non-square grid");
}

/// `qwen4_mm` Q4_K F16: row-major vs N-tile-major (`SWAP_GRID`) at Qwen prefill shapes.
#[test]
#[ignore]
fn qwen4_mm_f16_swap_bench() {
    use kernels::qwen4::{pipe_q4_mm_acc_grid, PcQ4Mm, Q4_MM_Q4K};
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    let dummy = gpu.alloc(16).unwrap();
    for &(m, k, n, bm, bn) in &[
        (5120usize, 6656usize, 483usize, 128u32, 128u32),
        (5120, 6656, 483, 128, 256),
        (5120, 6656, 256, 128, 128),
        (19968, 6656, 512, 128, 128),
        (6656, 19968, 512, 128, 128),
    ] {
        let (codes, params) = q4k_rows(m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let x16: Vec<u16> = (0..n * k).map(|i| half::f16::from_f32((((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let mut time = |swap: bool| -> f64 {
            let pf = pipe_q4_mm_acc_grid(&gpu, Q4_MM_Q4K, true, 0, bm, bn, false, swap, &bc, &bp, &bx16, &by, &dummy, &dummy).unwrap();
            let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
            let (gx, gy) = if swap { ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm)) } else { ((m as u32).div_ceil(bm), (n as u32).div_ceil(bn)) };
            let cmd = gpu.record_items(&[Item::Dispatch3(&pf, bytemuck::bytes_of(&pc), gx, gy, 1, true)]).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..10 { gpu.submit_recorded(&cmd).unwrap(); }
            t.elapsed().as_secs_f64() / 10.0
        };
        let s0 = time(false);
        let s1 = time(true);
        eprintln!("qwen4_mm F16 {m:5}x{k:5}x{n:3} {bm}x{bn}: row {:.2} ms | swap {:.2} ms | {:.2}x", s0*1e3, s1*1e3, s0/s1);
    }
}

/// Wider token tile A/B on `gemm_kq_xmx` Q4_K: 64 rows x 64 tokens (WG 128) vs the
/// `-DXMX_T128=1` variant (64 rows x 128 tokens, WG 256 = 4 row x 4 token SIMD16 subgroups).
/// Both run the token-tile-major grid (`swap = 1`, the production prefill path). Outputs must be
/// bit-identical (the per-k32 int32 mma sums and the f32 scale fma order are unchanged).
#[test]
#[ignore]
fn gemm_kq_xmx_q4k_t128_bench() {
    use kernels::inkling::GEMM_KQ_XMX_T128_SPV;
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let iters = 5u32;
    for &(m, k, n) in &[
        (6144usize, 2048usize, 512usize),
        (4096, 6656, 96),
        (4096, 6656, 256),
        (19968, 6656, 256),
        (6656, 19968, 256),
        (19968, 6656, 512),
        (4096, 6656, 768),
        (19968, 6656, 1024),
    ] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q4k_rows(m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let px = pipe_gemm_kq(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by).unwrap();
        let px128 = gpu
            .new_pipe_sg(GEMM_KQ_XMX_T128_SPV, &[&bc, &bp, &ba, &bs, &by], 16, 256, &[(0, 5), (1, 128), (2, 16)], Some(16))
            .unwrap();
        let nx = (m as u32).div_ceil(64);
        let pc = |n_tok: u32| PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok, pad: 1 };
        let mut time = |p: &vk::Pipe, nt: u32| -> (f64, Vec<f32>) {
            let pc = pc(n as u32);
            let cmd = gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), nt, nx, 1, true)]).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            let secs = t.elapsed().as_secs_f64() / iters as f64;
            let mut out = vec![0f32; n * m];
            gpu.submit_recorded(&cmd).unwrap();
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut out)).unwrap();
            (secs, out)
        };
        // Two alternating rounds: the GPU power profile drifts, so compare paired samples.
        let (s64a, a) = time(&px, (n as u32).div_ceil(64));
        let (s128a, b) = time(&px128, (n as u32).div_ceil(128));
        let (s64b, a2) = time(&px, (n as u32).div_ceil(64));
        let (s128b, _) = time(&px128, (n as u32).div_ceil(128));
        assert!(a == b && a == a2, "t128 output differs from t64 at m={m} k={k} n={n}");
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let r64 = (s64a + s64b) / 2.0;
        let r128 = (s128a + s128b) / 2.0;
        eprintln!(
            "Q4_K {m:5}x{k:5}x{n:4}: t64 {:.2} ms ({:.2} TF/s) | t128 {:.2} ms ({:.2} TF/s; {:.2}x) | {:.2}/{:.2} vs {:.2}/{:.2} ms",
            r64 * 1e3, flops / r64 / 1e12, r128 * 1e3, flops / r128 / 1e12, r64 / r128,
            s64a * 1e3, s64b * 1e3, s128a * 1e3, s128b * 1e3
        );
    }
}

/// Q8_0 prefill GEMM A/B on Intel Xe (Hy-MT3 shapes): `gemm_q8` (dp4a, 256 threads, 64x64) vs
/// the `gemm_kq_xmx` FORMAT 0 path (XMX 8x16x32, 64x64 t64 / 64x128 t128, token-tile-major grid).
#[test]
#[ignore]
fn gemm_kq_q8_xmx_vs_q8_bench() {
    use kernels::inkling::GEMM_KQ_XMX_T128_SPV;
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let iters = 5u32;
    for &(m, k, n) in &[(2048usize, 2048usize, 512usize), (512, 2048, 512), (2048, 2048, 128), (2048, 2048, 64)] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let (codes, params) = q8_0_rows(&xf, n, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() * 2) as u64).unwrap();
        gpu.write_buf(&bp, bytemuck::cast_slice(&params)).unwrap();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let pd = pipe_gemm_kq(&gpu, quant::Canonical::Q8, &bc, &bp, &ba, &bs, &by).unwrap();
        let pdq = kernels::inkling::pipe_gemm_q8(&gpu, &bc, &bp, &ba, &bs, &by).unwrap();
        let px128 = gpu
            .new_pipe_sg(GEMM_KQ_XMX_T128_SPV, &[&bc, &bp, &ba, &bs, &by], 16, 256, &[(0, 0), (1, 32), (2, 2)], Some(16))
            .unwrap();
        let nr = (m as u32).div_ceil(64);
        let mut run = |p: &vk::Pipe, pc: &PcGemm, gx: u32, gy: u32| -> (f64, Vec<f32>) {
            let cmd = gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(pc), gx, gy, 1, true)]).unwrap();
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            let secs = t.elapsed().as_secs_f64() / iters as f64;
            let mut out = vec![0f32; n * m];
            gpu.submit_recorded(&cmd).unwrap();
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut out)).unwrap();
            (secs, out)
        };
        // gemm_q8: PcGemm n_blocks = k/32, pad = 0, grid (rows/64, tok/64).
        let q8_pc = PcGemm { n_rows: m as u32, n_blocks: (k / 32) as u32, n_tok: n as u32, pad: 0 };
        let (sq, a) = run(&pdq, &q8_pc, nr, (n as u32).div_ceil(64));
        // gemm_kq_xmx (FORMAT 0 = Q8_0): n_blocks = k/256, token-tile-major grid, t64 / t128.
        let xmx_pc = |tile: u32| PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
        let (s64, b64) = run(&pd, &xmx_pc(64), (n as u32).div_ceil(64), nr);
        let (s128, b128) = run(&px128, &xmx_pc(128), (n as u32).div_ceil(128), nr);
        assert!(a == b64, "xmx64 Q8 output differs from dp4a gemm_q8 at m={m} k={k} n={n}");
        assert!(a == b128, "xmx128 Q8 output differs from dp4a gemm_q8 at m={m} k={k} n={n}");
        let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        eprintln!(
            "Q8 {m:5}x{k:5}x{n:3}: dp4a {:.2} ms ({:.2} TF/s) | xmx64 {:.2} ms ({:.2} TF/s) | xmx128 {:.2} ms ({:.2} TF/s) | {:.2}x/{:.2}x | d64={:.2e} d128={:.2e}",
            sq * 1e3, flops / sq / 1e12, s64 * 1e3, flops / s64 / 1e12, s128 * 1e3, flops / s128 / 1e12,
            sq / s64, sq / s128, md(&a, &b64), md(&a, &b128)
        );
    }
}

/// Dense prefill GEMM A/B on Intel Xe: F16 `qwen4_mm` (128x128, token-tile-major grid — what
/// `Qwen35Prefill` uses) vs int8 XMX `gemm_kq_xmx` (Q4_K, t64 / t128, swap grid), on the dense
/// Qwen3.5-4B (2560x9216), 9B (4096x12288) and 3.8-27B (5120x17408) shapes at their prefill
/// chunk sizes. Alternating rounds because the GPU power profile drifts.
#[test]
#[ignore]
fn dense_prefill_q4k_int8_vs_f16_bench() {
    use kernels::inkling::{GEMM_KQ_XMX_T128_SPV, pipe_gemm_kq_xmx_t128};
    use kernels::qwen4::{pipe_q4_mm_acc_grid, PcQ4Mm, Q4_MM_Q4K};
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !gpu.coop_mat_i8_xmx {
        eprintln!("skipping: no Intel XMX int8 cooperative matrix (8x16x32 S8->S32)");
        return;
    }
    let iters = 5u32;
    for &(m, k, n) in &[
        (17408usize, 5120usize, 128usize),
        (5120, 17408, 128),
        (5120, 5120, 128),
        (17408, 5120, 256),
        (12288, 4096, 512),
        (4096, 12288, 512),
        (9216, 2560, 1024),
        (2560, 9216, 1024),
        (2560, 2560, 1024),
    ] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let (codes, params) = q4k_rows(m, k);
        let bc = gpu.alloc((codes.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc((params.len() as u64).max(4)).unwrap();
        gpu.write_buf(&bp, &params).unwrap();
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by_f16 = gpu.alloc((n * m * 4) as u64).unwrap();
        let by_i64 = gpu.alloc((n * m * 4) as u64).unwrap();
        let by_i128 = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let p_f16 = pipe_q4_mm_acc_grid(&gpu, Q4_MM_Q4K, true, 0, 128, 128, false, true, &bc, &bp, &bx16, &by_f16, &dummy, &dummy).unwrap();
        let p_i64 = pipe_gemm_kq(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by_i64).unwrap();
        let p_i128 = pipe_gemm_kq_xmx_t128(&gpu, quant::Canonical::Q4K, &bc, &bp, &ba, &bs, &by_i128).unwrap().unwrap();
        let _ = GEMM_KQ_XMX_T128_SPV;
        let mr = (m as u32).div_ceil(128);
        let mut run = |p: &vk::Pipe, out: &vk::Buf, kind: u8, tile: u32| -> (f64, Vec<f32>) {
            let cmd = match kind {
                0 => {
                    let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
                    gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), (n as u32).div_ceil(128), mr, 1, true)]).unwrap()
                }
                _ => {
                    let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: 1 };
                    gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), (n as u32).div_ceil(tile), (m as u32).div_ceil(64), 1, true)]).unwrap()
                }
            };
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            let secs = t.elapsed().as_secs_f64() / iters as f64;
            let mut v = vec![0f32; n * m];
            gpu.submit_recorded(&cmd).unwrap();
            gpu.read_buf(out, bytemuck::cast_slice_mut(&mut v)).unwrap();
            (secs, v)
        };
        let (f0, fref) = run(&p_f16, &by_f16, 0, 128);
        let (a0, v64) = run(&p_i64, &by_i64, 1, 64);
        let (b0, v128) = run(&p_i128, &by_i128, 1, 128);
        let (b1, _) = run(&p_i128, &by_i128, 1, 128);
        let (a1, _) = run(&p_i64, &by_i64, 1, 64);
        let (f1, _) = run(&p_f16, &by_f16, 0, 128);
        let sf = (f0 + f1) / 2.0;
        let s64 = (a0 + a1) / 2.0;
        let s128 = (b0 + b1) / 2.0;
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let scale = fref.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-6);
        let rel = |v: &[f32]| fref.iter().zip(v).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
        eprintln!(
            "Q4_K {m:5}x{k:5}x{n:4}: F16 {:.2} ms ({:.2} TF/s) | i8-t64 {:.2} ms ({:.2} TF/s; {:.2}x) | i8-t128 {:.2} ms ({:.2} TF/s; {:.2}x) | relerr {:.1e}/{:.1e}",
            sf * 1e3, flops / sf / 1e12, s64 * 1e3, flops / s64 / 1e12, sf / s64,
            s128 * 1e3, flops / s128 / 1e12, sf / s128, rel(&v64), rel(&v128)
        );
    }
}

/// Decision-engine dense GEMM A/B on Intel Xe (`gemm_kq_xmx`, t64 / t128, token-tile-major grid)
/// and AMD RDNA 3/3.5 (`gemm_kq_wmma`, row-major): F16 `qwen4_mm` tiles with SWAP_GRID vs the int8
/// cooperative-matrix GEMM at the real pplx-decider-flash (Q8_0 weights, Qwen3.5-4B backbone) and
/// Nemotron-3.5-Decision-8B (Q4_K) shapes and prompt lengths.
#[test]
#[ignore]
fn decider_dense_gemm_bench() {
    use kernels::inkling::pipe_gemm_kq_xmx_t128;
    use kernels::qwen4::{pipe_q4_mm_acc_grid, PcQ4Mm, Q4_MM_Q4K, Q4_MM_Q8};
    use std::time::Instant;
    let Ok(gpu) = Gpu::new() else { return };
    if !(gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3) {
        eprintln!("skipping: no int8 cooperative matrix (Intel XMX / AMD RDNA WMMA)");
        return;
    }
    let iters = 5u32;
    // (label, format, m rows, k, n tokens)
    for &(label, q8, m, k, n) in &[
        ("flash-q", true, 8192usize, 2560usize, 288usize),
        ("flash-k/v", true, 1024, 2560, 288),
        ("flash-o", true, 2560, 4096, 288),
        ("flash-qkv_gate", true, 12288, 2560, 288),
        ("flash-ff-gate/up", true, 9216, 2560, 288),
        ("flash-ff-down", true, 2560, 9216, 288),
        ("flash-qkv_gate-700", true, 12288, 2560, 700),
        ("flash-ff-down-700", true, 2560, 9216, 700),
        ("ned8b-q", false, 4096, 4096, 288),
        ("ned8b-ff-gate/up", false, 14336, 4096, 288),
        ("ned8b-ff-down", false, 4096, 14336, 288),
        ("ned8b-ff-down-700", false, 4096, 14336, 700),
    ] {
        let xf: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.05).collect();
        let x16: Vec<u16> = xf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let bx16 = gpu.alloc((x16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx16, bytemuck::cast_slice(&x16)).unwrap();
        let bc; let bp; let fmt;
        if q8 {
            let wf: Vec<f32> = (0..m * k).map(|i| (((i * 7 + 3) % 251) as f32 - 125.0) * 0.02).collect();
            let (c, p) = q8_0_rows(&wf, m, k);
            bc = gpu.alloc((c.len() as u64).max(4)).unwrap();
            gpu.write_buf(&bc, &c).unwrap();
            bp = gpu.alloc((p.len() * 2) as u64).unwrap();
            gpu.write_buf(&bp, bytemuck::cast_slice(&p)).unwrap();
            fmt = Q4_MM_Q8;
        } else {
            let (c, p) = q4k_rows(m, k);
            bc = gpu.alloc((c.len() as u64).max(4)).unwrap();
            gpu.write_buf(&bc, &c).unwrap();
            bp = gpu.alloc((p.len() as u64).max(4)).unwrap();
            gpu.write_buf(&bp, &p).unwrap();
            fmt = Q4_MM_Q4K;
        }
        let ba = gpu.alloc((n * k) as u64).unwrap();
        let bs = gpu.alloc((n * (k / 32) * 4) as u64).unwrap();
        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let dummy = gpu.alloc(16).unwrap();
        let pq = pipe_vit_op(&gpu, VIT_OP_QUANT_Q8, &bx16, &ba, &bs, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pq, &q4_op_push(VIT_OP_QUANT_Q8, k as u32, 0, 0, 0, 0, 0.0, 0.0), 1, n as u32, true)], 1).unwrap();
        let canon = if q8 { quant::Canonical::Q8 } else { quant::Canonical::Q4K };
        let pi64 = pipe_gemm_kq(&gpu, canon, &bc, &bp, &ba, &bs, &by).unwrap();
        let pi128 = if gpu.coop_mat_i8_xmx {
            pipe_gemm_kq_xmx_t128(&gpu, canon, &bc, &bp, &ba, &bs, &by).unwrap()
        } else {
            None
        };
        let mut time = |p: &vk::Pipe, swap: bool, kind: u8, bm: u32, bn: u32, tile: u32| -> f64 {
            let nr = (m as u32).div_ceil(bm);
            let nt = (n as u32).div_ceil(bn);
            let (gx, gy) = if swap { (nt, nr) } else { (nr, nt) };
            let cmd = if kind == 0 {
                let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
                gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), gx, gy, 1, true)]).unwrap()
            } else {
                let pc = PcGemm { n_rows: m as u32, n_blocks: (k / 256) as u32, n_tok: n as u32, pad: u32::from(swap) };
                let _ = tile;
                gpu.record_items(&[Item::Dispatch3(p, bytemuck::bytes_of(&pc), gx, gy, 1, true)]).unwrap()
            };
            for _ in 0..2 { gpu.submit_recorded(&cmd).unwrap(); }
            let t = Instant::now();
            for _ in 0..iters { gpu.submit_recorded(&cmd).unwrap(); }
            t.elapsed().as_secs_f64() / iters as f64
        };
        let pf = |bm: u32, bn: u32| pipe_q4_mm_acc_grid(&gpu, fmt, true, 0, bm, bn, false, true, &bc, &bp, &bx16, &by, &dummy, &dummy).unwrap();
        let p64 = pf(64, 64); let p64x128 = pf(64, 128); let p128 = pf(128, 128);
        // Intel XMX `gemm_kq_xmx` uses token-tile-major (`swap`); RDNA `gemm_kq_wmma` is faster
        // row-major (its non-swap path keeps the GRP=2 L2 swizzle).
        let i8_swap = gpu.coop_mat_i8_xmx;
        let f64a = time(&p64, true, 0, 64, 64, 0);
        let f128a = time(&p64x128, true, 0, 64, 128, 0);
        let f256a = time(&p128, true, 0, 128, 128, 0);
        let i64a = time(&pi64, i8_swap, 1, 64, 64, 64);
        let i128a = pi128.as_ref().map(|p| time(p, i8_swap, 1, 64, 64, 128));
        let f64b = time(&p64, true, 0, 64, 64, 0);
        let f128b = time(&p64x128, true, 0, 64, 128, 0);
        let f256b = time(&p128, true, 0, 128, 128, 0);
        let i64b = time(&pi64, i8_swap, 1, 64, 64, 64);
        let i128b = pi128.as_ref().map(|p| time(p, i8_swap, 1, 64, 64, 128));
        let f64 = (f64a + f64b) / 2.0; let f128 = (f128a + f128b) / 2.0; let f256 = (f256a + f256b) / 2.0;
        let i64 = (i64a + i64b) / 2.0;
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        if let (Some(a), Some(b)) = (i128a, i128b) {
            let i128 = (a + b) / 2.0;
            eprintln!(
                "{label:18} {m:5}x{k:5}x{n:3}: F16 64x64 {:.2}ms ({:.1}TF/s) | 64x128 {:.2}ms | 128x128 {:.2}ms | i8-t64 {:.2}ms ({:.2}x64) | i8-t128 {:.2}ms ({:.2}x64, {:.2}x128x128)",
                f64 * 1e3, flops / f64 / 1e12, f128 * 1e3, f256 * 1e3,
                i64 * 1e3, f64 / i64, i128 * 1e3, f64 / i128, f256 / i128
            );
        } else {
            eprintln!(
                "{label:18} {m:5}x{k:5}x{n:3}: F16 64x64 {:.2}ms ({:.1}TF/s) | 64x128 {:.2}ms | 128x128 {:.2}ms | i8-t64 {:.2}ms ({:.2}x64) | i8-t128 n/a",
                f64 * 1e3, flops / f64 / 1e12, f128 * 1e3, f256 * 1e3, i64 * 1e3, f64 / i64
            );
        }
    }
}
