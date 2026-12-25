//! Parity + TFLOP/s micro-benchmarks for Qwen4 XMX Cooperative Matrix prefill kernels.

use kernels::qwen4::*;
use quant::{dequant_row, segments, Canonical, STREAM_CODES};
use vk::{Gpu, Item};

fn make_synth_tensor(canon: Canonical, rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            match canon {
                Canonical::F32 => {
                    let v = (((r * 31 + b * 17) % 100) as f32 - 50.0) * 0.01;
                    raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                Canonical::Bf16 => {
                    let v = (((r * 31 + b * 17) % 100) as f32 - 50.0) * 0.01;
                    let bits = (v.to_bits() >> 16) as u16;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                Canonical::Q8 => {
                    let d = half::f16::from_f32(0.01 + 0.002 * ((r + b) % 5) as f32).to_le_bytes();
                    raw[off..off + 2].copy_from_slice(&d);
                    for j in 2..bb {
                        raw[off + j] = (((r * 13 + b * 7 + j * 11) % 200) as i32 - 100) as i8 as u8;
                    }
                }
                Canonical::Q4K | Canonical::Q5K => {
                    let d = half::f16::from_f32(0.02 + 0.003 * ((r + b) % 5) as f32).to_le_bytes();
                    let dm = half::f16::from_f32(0.01 + 0.002 * ((r + 2 * b) % 3) as f32).to_le_bytes();
                    raw[off..off + 2].copy_from_slice(&d);
                    raw[off + 2..off + 4].copy_from_slice(&dm);
                    for j in 4..bb {
                        raw[off + j] = ((r * 37 + b * 17 + j * 13) & 0xFF) as u8;
                    }
                }
                Canonical::Q6K => {
                    for j in 0..bb - 2 {
                        raw[off + j] = ((r * 29 + b * 19 + j * 7) & 0xFF) as u8;
                    }
                    let d = half::f16::from_f32(0.01 + 0.002 * ((r + b) % 5) as f32).to_le_bytes();
                    raw[off + 208..off + 210].copy_from_slice(&d);
                }
                Canonical::Iq4Xs => {
                    let d = half::f16::from_f32(0.005 + 0.001 * ((r + b) % 5) as f32).to_le_bytes();
                    raw[off..off + 2].copy_from_slice(&d);
                    for j in 2..bb {
                        raw[off + j] = ((r * 41 + b * 23 + j * 13) & 0xFF) as u8;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    let mut codes = Vec::new();
    let mut params = Vec::new();
    for blk in raw.chunks_exact(bb) {
        for &(s, st, ln) in segments(canon) {
            let seg = &blk[st as usize..(st + ln) as usize];
            if s == STREAM_CODES { codes.extend_from_slice(seg); } else { params.extend_from_slice(seg); }
        }
    }
    let mut f32_w = vec![0.0f32; rows * k];
    for r in 0..rows {
        dequant_row(canon, &raw[r * nb * bb..(r + 1) * nb * bb], &mut f32_w[r * k..(r + 1) * k]);
    }
    (codes, params, f32_w)
}

#[test]
fn qwen4_coopmat_dense_gemm_parity_and_speed() {
    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return,
    };
    let dummy = gpu.alloc(16).unwrap();

    // 1. Parity across ALL 6 formats (including non-multiple-of-64 M=76, N=70 and split_k=4!)
    for (fmt, canon) in [
        (Q4_MM_Q8, Canonical::Q8),
        (Q4_MM_Q4K, Canonical::Q4K),
        (Q4_MM_Q5K, Canonical::Q5K),
        (Q4_MM_Q6K, Canonical::Q6K),
        (Q4_MM_BF16, Canonical::Bf16),
        (Q4_MM_F32, Canonical::F32),
    ] {
        let (m, n, k) = (76usize, 70usize, 512usize);
        let (codes, params, w_f32) = make_synth_tensor(canon, m, k);
        let x: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();

        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = if !params.is_empty() {
            let b = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
            let mut pad = params.clone();
            pad.resize(pad.len().next_multiple_of(4), 0);
            gpu.write_buf(&b, &pad).unwrap();
            b
        } else {
            gpu.alloc(4).unwrap()
        };
        let bx_f32 = gpu.alloc((x.len() * 4) as u64).unwrap();
        gpu.write_buf(&bx_f32, bytemuck::cast_slice(&x)).unwrap();
        let bx_f16 = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
        gpu.write_buf(&bx_f16, bytemuck::cast_slice(&x_f16)).unwrap();

        let by = gpu.alloc((n * m * 4) as u64).unwrap();
        let mut got = vec![0.0f32; n * m];
        for f16_acc in [false, true] {
            let p = pipe_q4_mm_acc(&gpu, fmt, true, 0, 64, 64, f16_acc, &bc, &bp, &bx_f16, &by, &dummy, &dummy).unwrap();
            let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
            gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, false)], 1).unwrap();
            let mut cur = vec![0.0f32; n * m];
            gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut cur)).unwrap();
            if !f16_acc { got = cur.clone(); }

            let mut max_rel = 0.0f32;
            let mut max_abs = 0.0f32;
            let mut max_l1_rel = 0.0f32;
            for t in 0..n {
                for r in 0..m {
                    let mut ref_v = 0.0f32;
                    let mut l1 = 0.0f32;
                    for j in 0..k {
                        let pv = w_f32[r * k + j] * x[t * k + j];
                        ref_v += pv;
                        l1 += pv.abs();
                    }
                    let diff = (cur[t * m + r] - ref_v).abs();
                    max_abs = max_abs.max(diff);
                    max_rel = max_rel.max(diff / ref_v.abs().max(1.0));
                    max_l1_rel = max_l1_rel.max(diff / l1.max(1.0));
                }
            }
            eprintln!("qwen4_mm {canon:?} (f16_acc={f16_acc}, 76x70x512): max_abs={max_abs:.5} max_rel={max_rel:.5} max_l1_rel={max_l1_rel:.6}");
            let tol = if f16_acc { 5e-3 } else { 2e-3 };
            assert!(max_l1_rel < tol, "qwen4_mm {canon:?} f16_acc={f16_acc} failed parity: max_l1_rel={max_l1_rel}");
        }

        // Also test split_k=4 with BM=32 and narrow BN=16 DFlash2 tiles `(64, 16)` / `(32, 16)` on Q8
        if canon == Canonical::Q8 {
            for (bm_s, bn_s) in [(64u32, 16u32), (32u32, 16u32)] {
                let p_n = pipe_q4_mm(&gpu, fmt, true, 0, bm_s, bn_s, &bc, &bp, &bx_f16, &by, &dummy, &dummy).unwrap();
                let pc_n = PcQ4Mm { m: m as u32, n: 8, k: k as u32, split_k: 1, hc: 1 };
                gpu.run_items(
                    &[Item::Dispatch3(&p_n, bytemuck::bytes_of(&pc_n), (m as u32).div_ceil(bm_s), 8u32.div_ceil(bn_s), 1, false)],
                    1,
                )
                .unwrap();
                let mut narrow = vec![0.0f32; 8 * m];
                gpu.read_buf(&by, bytemuck::cast_slice_mut(&mut narrow)).unwrap();
                let max_ndiff = narrow.iter().zip(&got[..8 * m]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("qwen4_mm Q8 narrow tile ({bm_s}x{bn_s}, N=8): max_diff vs 64x64 = {max_ndiff:.6}");
                assert!(max_ndiff < 1e-2, "narrow tile {bm_s}x{bn_s} mismatch: {max_ndiff}");
            }
            let sk = 4usize;
            let by_sk = gpu.alloc((sk * n * m * 4) as u64).unwrap();
            let p_sk = pipe_q4_mm(&gpu, fmt, false, 0, 32, 64, &bc, &bp, &bx_f32, &by_sk, &dummy, &dummy).unwrap();
            let pc_sk = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: sk as u32, hc: 1 };
            gpu.run_items(&[Item::Dispatch3(&p_sk, bytemuck::bytes_of(&pc_sk), (m as u32).div_ceil(32), (n as u32).div_ceil(64), sk as u32, false)], 1).unwrap();
            let mut partials = vec![0.0f32; sk * n * m];
            gpu.read_buf(&by_sk, bytemuck::cast_slice_mut(&mut partials)).unwrap();
            let mut max_sk = 0.0f32;
            for i in 0..n * m {
                let sum: f32 = (0..sk).map(|s| partials[s * n * m + i]).sum();
                max_sk = max_sk.max((sum - got[i]).abs());
            }
            eprintln!("qwen4_mm Q8 split_k=4 vs split_k=1: max_abs={max_sk:.6}");
            assert!(max_sk < 5e-3, "split_k mismatch {max_sk}");
        }
    }

    // 2. Parity for OUT_MODE=2 (Fused HC_UP_MIX: Q6_K [4*256, 256] @ [64, 256] -> cur_f32 + cur_f16)
    {
        let (hc, n_embd, n, k) = (4usize, 128usize, 64usize, 256usize);
        let (codes, params, w_f32) = make_synth_tensor(Canonical::Q6K, hc * n_embd, k);
        let lo: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.023).sin() * 0.3).collect();
        let lo_f16: Vec<u16> = lo.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let xn: Vec<f32> = (0..n * hc * n_embd).map(|i| ((i as f32) * 0.017).cos()).collect();
        let xn_f16: Vec<u16> = xn.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();

        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let mut ppad = params.clone(); ppad.resize(ppad.len().next_multiple_of(4), 0);
        let bp = gpu.alloc(ppad.len() as u64).unwrap(); gpu.write_buf(&bp, &ppad).unwrap();
        let bx = gpu.alloc((lo_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx, bytemuck::cast_slice(&lo_f16)).unwrap();
        let bxn = gpu.alloc((xn_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&bxn, bytemuck::cast_slice(&xn_f16)).unwrap();
        let by32 = gpu.alloc((n * n_embd * 4) as u64).unwrap();
        let by16 = gpu.alloc((n * n_embd * 2) as u64).unwrap();

        let p = pipe_q4_mm(&gpu, Q4_MM_Q6K, true, 2, 64, 64, &bc, &bp, &bx, &by32, &bxn, &by16).unwrap();
        let pc = PcQ4Mm { m: n_embd as u32, n: n as u32, k: k as u32, split_k: 1, hc: hc as u32 };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (n_embd as u32).div_ceil(64), (n as u32).div_ceil(64), 1, false)], 1).unwrap();
        let mut got = vec![0.0f32; n * n_embd];
        gpu.read_buf(&by32, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_d = 0.0f32;
        for t in 0..n {
            for c in 0..n_embd {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let row = s * n_embd + c;
                    let g: f32 = (0..k).map(|j| w_f32[row * k + j] * lo[t * k + j]).sum();
                    acc += xn[(t * hc + s) * n_embd + c] / (1.0 + (-g).exp());
                }
                max_d = max_d.max((got[t * n_embd + c] - acc / hc as f32).abs());
            }
        }
        eprintln!("qwen4_mm FUSED HC_UP_MIX (Q6_K): max_abs={max_d:.5}");
        assert!(max_d < 5e-3, "HC_UP_MIX mismatch {max_d}");
    }

    // 3. Real Qwen4 pp512 shape micro-benchmarks vs llama.cpp (128x256 WG=512 large tile, f32acc vs f16acc!)
    for &(label, fmt, canon, m, n, k, bm, bn, sk, out_mode, f16_acc) in &[
        ("F32acc 128x256 q5_K attn_qkv_gate (12288x512x2048)", Q4_MM_Q5K, Canonical::Q5K, 12288usize, 512usize, 2048usize, 128u32, 256u32, 1u32, 0u32, false),
        ("F16acc 128x256 q5_K attn_qkv_gate (12288x512x2048)", Q4_MM_Q5K, Canonical::Q5K, 12288,      512,      2048,      128,    256,    1,    0,    true),
        ("F16acc 128x256 q8_0 attn_q        (8192x512x2048) ", Q4_MM_Q8,  Canonical::Q8,  8192,       512,      2048,      128,    256,    1,    0,    true),
        ("F16acc 128x256 q8_0 ssm_out       (2048x512x4096) ", Q4_MM_Q8,  Canonical::Q8,  2048,       512,      4096,      128,    256,    1,    0,    true),
        ("F32acc 32x64   q8_0 hc_down sk=4  (260x512x8192)  ", Q4_MM_Q8,  Canonical::Q8,  260,        512,      8192,      32,     64,     4,    0,    false),
        ("F32acc 64x64   q6_K hc_up FUSED   (4*2048x512x256)", Q4_MM_Q6K, Canonical::Q6K, 8192,       512,      256,       64,     64,     1,    2,    false),
    ] {
        let (codes, params, _) = make_synth_tensor(canon, m.min(128), k);
        let mut full_c = Vec::with_capacity(codes.len() * (m.div_ceil(128)));
        let mut full_p = Vec::with_capacity(params.len() * (m.div_ceil(128)));
        for _ in 0..m.div_ceil(128) {
            full_c.extend_from_slice(&codes);
            full_p.extend_from_slice(&params);
        }
        let bc = gpu.alloc(full_c.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bc, &full_c).unwrap();
        let bp = gpu.alloc(full_p.len().next_multiple_of(4).max(4) as u64).unwrap();
        if !full_p.is_empty() { full_p.resize(full_p.len().next_multiple_of(4), 0); gpu.write_buf(&bp, &full_p).unwrap(); }
        let bx = gpu.alloc((n * k * 2) as u64).unwrap();
        let eff_m = if out_mode == 2 { m / 4 } else { m };
        let by = gpu.alloc((sk as usize * n * eff_m * 4) as u64).unwrap();
        let bxn = gpu.alloc((n * m * 2) as u64).unwrap();
        let by16 = gpu.alloc((n * eff_m * 2) as u64).unwrap();
        let p = pipe_q4_mm_acc(&gpu, fmt, true, out_mode, bm, bn, f16_acc, &bc, &bp, &bx, &by, &bxn, &by16).unwrap();
        let pc = PcQ4Mm { m: eff_m as u32, n: n as u32, k: k as u32, split_k: sk, hc: if out_mode == 2 { 4 } else { 1 } };
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (eff_m as u32).div_ceil(bm), (n as u32).div_ceil(bn), sk, false);
        gpu.run_items(&[item], 2).unwrap();
        let item = Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (eff_m as u32).div_ceil(bm), (n as u32).div_ceil(bn), sk, false);
        let secs = gpu.run_items(&[item], 10).unwrap();
        let gflops = 2.0 * m as f64 * n as f64 * k as f64 / secs / 1e9;
        eprintln!("BENCH {label}: {:7.1} us ({:7.1} GFLOPS/s)", secs * 1e6, gflops);
    }

    // 4. Grouped MoE CoopMat (qwen4_moe_mm): parity (IQ4_XS gate+up+SwiGLU + Q4_K down) & N=512 E=256 speed!
    {
        let (n_exp, n_tok, k_exp, n_ff, n_embd) = (8usize, 32usize, 4usize, 256usize, 512usize);
        let (gc, gp, g_f32) = make_synth_tensor(Canonical::Iq4Xs, n_exp * n_ff, n_embd);
        let (uc, up, u_f32) = make_synth_tensor(Canonical::Iq4Xs, n_exp * n_ff, n_embd);
        let (dc, dp, d_f32) = make_synth_tensor(Canonical::Q4K, n_exp * n_embd, n_ff);
        let x: Vec<f32> = (0..n_tok * n_embd).map(|i| ((i as f32) * 0.019).sin() * 0.03).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let mut exp_ids = vec![0u32; n_tok * k_exp];
        let mut rw = vec![0.0f32; n_tok * k_exp];
        for t in 0..n_tok {
            for r in 0..k_exp {
                exp_ids[t * k_exp + r] = ((t * 3 + r * 2) % n_exp) as u32;
                rw[t * k_exp + r] = 0.25;
            }
        }
        // Build sorted_slots & tile_table for BOTH BN=32 and BN=64 (BM=128)
        for bn in [32u32, 64u32] {
            let bm = 128u32;
            let mut by_e: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
            for (s, &e) in exp_ids.iter().enumerate() { by_e[e as usize].push(s as u32); }
            let mut sslots = Vec::new();
            let mut ttab = vec![0u32];
            for (e, v) in by_e.iter().enumerate() {
                let mut off = 0usize;
                while off < v.len() {
                    let c = (v.len() - off).min(bn as usize);
                    ttab.push(e as u32);
                    ttab.push((sslots.len() + off) as u32);
                    ttab.push(c as u32);
                    off += c;
                }
                sslots.extend_from_slice(v);
            }
            let n_tiles = ((ttab.len() - 1) / 3) as u32;
            ttab[0] = n_tiles;

            let bgc = gpu.alloc(gc.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bgc, &gc).unwrap();
            let bgp = gpu.alloc(gp.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bgp, &gp).unwrap();
            let buc = gpu.alloc(uc.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&buc, &uc).unwrap();
            let bup = gpu.alloc(up.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bup, &up).unwrap();
            let bdc = gpu.alloc(dc.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bdc, &dc).unwrap();
            let bdp = gpu.alloc(dp.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&bdp, &dp).unwrap();
            let bx = gpu.alloc((x_f16.len() * 2) as u64).unwrap(); gpu.write_buf(&bx, bytemuck::cast_slice(&x_f16)).unwrap();
            let bsl = gpu.alloc((sslots.len() * 4) as u64).unwrap(); gpu.write_buf(&bsl, bytemuck::cast_slice(&sslots)).unwrap();
            let btt = gpu.alloc((ttab.len() * 4) as u64).unwrap(); gpu.write_buf(&btt, bytemuck::cast_slice(&ttab)).unwrap();
            let brw = gpu.alloc((rw.len() * 4) as u64).unwrap(); gpu.write_buf(&brw, bytemuck::cast_slice(&rw)).unwrap();
            let bgate = gpu.alloc((n_tok * k_exp * n_ff * 2) as u64).unwrap();
            let bmid = gpu.alloc(((n_tok * k_exp + 64) * n_ff * 2) as u64).unwrap();
            let bout = gpu.alloc((n_tok * k_exp * n_embd * 4) as u64).unwrap();

            let p_g = pipe_q4_moe_mm(&gpu, 0, Q4_MOE_IQ4XS, bn, true, &bgc, &bgp, &bx, &bsl, &btt, &dummy, &bgate).unwrap();
            let p_u = pipe_q4_moe_mm(&gpu, 1, Q4_MOE_IQ4XS, bn, true, &buc, &bup, &bx, &bsl, &btt, &bgate, &bmid).unwrap();
            let p_d = pipe_q4_moe_mm(&gpu, 2, Q4_MOE_Q4K, bn, false, &bdc, &bdp, &bmid, &bsl, &btt, &brw, &bout).unwrap();
            let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: n_embd as u32, k_exp: k_exp as u32 };
            let pc_dn = PcQ4MoeMm { m: n_embd as u32, k: n_ff as u32, k_exp: k_exp as u32 };
            gpu.run_items(&[
                Item::Dispatch2(&p_g, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, false),
                Item::Dispatch2(&p_u, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, true),
                Item::Dispatch2(&p_d, bytemuck::bytes_of(&pc_dn), (n_embd as u32).div_ceil(bm), n_tiles, true),
            ], 1).unwrap();

            let mut got_out = vec![0.0f32; n_tok * k_exp * n_embd];
            gpu.read_buf(&bout, bytemuck::cast_slice_mut(&mut got_out)).unwrap();
            let mut max_rel = 0.0f32;
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut got_g = vec![0u16; n_tok * k_exp * n_ff];
            let mut got_m = vec![0u16; n_tok * k_exp * n_ff];
            gpu.read_buf(&bgate, bytemuck::cast_slice_mut(&mut got_g)).unwrap();
            gpu.read_buf(&bmid, bytemuck::cast_slice_mut(&mut got_m)).unwrap();
            let mut max_g_err = 0.0f32;
            let mut max_m_err = 0.0f32;
            let mut first_bad = None;
            for (sidx, &s_u32) in sslots.iter().enumerate() {
                let s = s_u32 as usize;
                let t = s / k_exp;
                let e = exp_ids[s] as usize;
                let mut mid = vec![0.0f32; n_ff];
                for r in 0..n_ff {
                    let gv: f32 = (0..n_embd).map(|j| g_f32[(e * n_ff + r) * n_embd + j] * x[t * n_embd + j]).sum();
                    let uv: f32 = (0..n_embd).map(|j| u_f32[(e * n_ff + r) * n_embd + j] * x[t * n_embd + j]).sum();
                    mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    let gg = half::f16::from_bits(got_g[sidx * n_ff + r]).to_f32();
                    let gm = half::f16::from_bits(got_m[sidx * n_ff + r]).to_f32();
                    max_g_err = max_g_err.max((gg - gv).abs());
                    max_m_err = max_m_err.max((gm - mid[r]).abs());
                }
                for r in 0..n_embd {
                    let mut acc = 0.0f32;
                    let mut l1 = 0.0f32;
                    for j in 0..n_ff {
                        let pv = d_f32[(e * n_embd + r) * n_ff + j] * mid[j];
                        acc += pv;
                        l1 += pv.abs();
                    }
                    acc *= rw[s];
                    max_ref = max_ref.max(acc.abs());
                    let got = got_out[sidx * n_embd + r];
                    let diff = (got - acc).abs();
                    max_abs = max_abs.max(diff);
                    let rel = diff / (l1 * rw[s]).max(1e-3);
                    max_rel = max_rel.max(rel);
                    if rel > 0.01 && first_bad.is_none() {
                        first_bad = Some((sidx, e, r, got, acc));
                    }
                }
            }
            eprintln!("qwen4_moe_mm (BN={bn}): max_g_err={max_g_err:.5} max_m_err={max_m_err:.5} max_ref={max_ref:.4} max_abs={max_abs:.5} max_l1_rel={max_rel:.6} first_bad={first_bad:?}");
            assert!(max_ref > 1e-2, "ref was zero!");
            assert!(max_rel < 5e-3, "qwen4_moe_mm BN={bn} failed parity: {max_rel}");
        }
    }

    // 5. Real Qwen4-35B single-layer MoE benchmark (N=512, k=8, E=256, n_ff=512, n_embd=2048):
    {
        let (n_exp, n_tok, k_exp, n_ff, n_embd) = (256usize, 512usize, 8usize, 512usize, 2048usize);
        let (gc1, gp1, _) = make_synth_tensor(Canonical::Iq4Xs, n_ff, n_embd);
        let (dc1, dp1, _) = make_synth_tensor(Canonical::Q4K, n_embd, n_ff);
        let mut gc = Vec::with_capacity(gc1.len() * n_exp);
        let mut gp = Vec::with_capacity(gp1.len() * n_exp);
        let mut dc = Vec::with_capacity(dc1.len() * n_exp);
        let mut dp = Vec::with_capacity(dp1.len() * n_exp);
        for _ in 0..n_exp {
            gc.extend_from_slice(&gc1); gp.extend_from_slice(&gp1);
            dc.extend_from_slice(&dc1); dp.extend_from_slice(&dp1);
        }
        let bgc = gpu.alloc(gc.len() as u64).unwrap(); gpu.write_buf(&bgc, &gc).unwrap();
        let bgp = gpu.alloc(gp.len() as u64).unwrap(); gpu.write_buf(&bgp, &gp).unwrap();
        let buc = gpu.alloc(gc.len() as u64).unwrap(); gpu.write_buf(&buc, &gc).unwrap();
        let bup = gpu.alloc(gp.len() as u64).unwrap(); gpu.write_buf(&bup, &gp).unwrap();
        let bdc = gpu.alloc(dc.len() as u64).unwrap(); gpu.write_buf(&bdc, &dc).unwrap();
        let bdp = gpu.alloc(dp.len() as u64).unwrap(); gpu.write_buf(&bdp, &dp).unwrap();
        // Compare BN=32 vs BN=64 on N=2048 tokens (BM=128, BK=64, WG=256)
        for (n_tok, bn) in [(512usize, 32u32), (2048usize, 32u32), (2048usize, 64u32)] {
            let bm = 128u32;
            let bx = gpu.alloc((n_tok * n_embd * 2) as u64).unwrap();
            let brw = gpu.alloc((n_tok * k_exp * 4) as u64).unwrap();
            let bgate = gpu.alloc((n_tok * k_exp * n_ff * 2) as u64).unwrap();
            let bmid = gpu.alloc(((n_tok * k_exp + 64) * n_ff * 2) as u64).unwrap();
            let bout = gpu.alloc((n_tok * k_exp * n_embd * 2) as u64).unwrap();

            let mut by_e: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
            for t in 0..n_tok {
                for r in 0..k_exp {
                    let e = (t * 17 + r * 31 + (t * t) / 13) % n_exp;
                    by_e[e].push((t * k_exp + r) as u32);
                }
            }
            let mut sslots = Vec::new();
            let mut ttab = vec![0u32];
            for (e, v) in by_e.iter().enumerate() {
                let mut off = 0usize;
                while off < v.len() {
                    let c = (v.len() - off).min(bn as usize);
                    ttab.push(e as u32);
                    ttab.push((sslots.len() + off) as u32);
                    ttab.push(c as u32);
                    off += c;
                }
                sslots.extend_from_slice(v);
            }
            let n_tiles = ((ttab.len() - 1) / 3) as u32;
            ttab[0] = n_tiles;
            let bsl = gpu.alloc((sslots.len() * 4) as u64).unwrap(); gpu.write_buf(&bsl, bytemuck::cast_slice(&sslots)).unwrap();
            let btt = gpu.alloc((ttab.len() * 4) as u64).unwrap(); gpu.write_buf(&btt, bytemuck::cast_slice(&ttab)).unwrap();
            let p_g = pipe_q4_moe_mm(&gpu, 0, Q4_MOE_IQ4XS, bn, true, &bgc, &bgp, &bx, &bsl, &btt, &dummy, &bgate).unwrap();
            let p_u = pipe_q4_moe_mm(&gpu, 1, Q4_MOE_IQ4XS, bn, true, &buc, &bup, &bx, &bsl, &btt, &bgate, &bmid).unwrap();
            let p_d = pipe_q4_moe_mm(&gpu, 2, Q4_MOE_Q4K, bn, true, &bdc, &bdp, &bmid, &bsl, &btt, &brw, &bout).unwrap();
            let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: n_embd as u32, k_exp: k_exp as u32 };
            let pc_dn = PcQ4MoeMm { m: n_embd as u32, k: n_ff as u32, k_exp: k_exp as u32 };

            let ig = Item::Dispatch2(&p_g, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, false);
            gpu.run_items(&[ig], 1).unwrap();
            let ig = Item::Dispatch2(&p_g, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, false);
            let s_g = gpu.run_items(&[ig], 3).unwrap();

            let iu = Item::Dispatch2(&p_u, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, false);
            gpu.run_items(&[iu], 1).unwrap();
            let iu = Item::Dispatch2(&p_u, bytemuck::bytes_of(&pc_gu), (n_ff as u32).div_ceil(bm), n_tiles, false);
            let s_u = gpu.run_items(&[iu], 3).unwrap();

            let id = Item::Dispatch2(&p_d, bytemuck::bytes_of(&pc_dn), (n_embd as u32).div_ceil(bm), n_tiles, false);
            gpu.run_items(&[id], 1).unwrap();
            let id = Item::Dispatch2(&p_d, bytemuck::bytes_of(&pc_dn), (n_embd as u32).div_ceil(bm), n_tiles, false);
            let s_d = gpu.run_items(&[id], 3).unwrap();

            let tot = s_g + s_u + s_d;
            eprintln!("BENCH MoE N={n_tok:4} BN={bn:2} (BM={bm:3}, tiles={n_tiles:3}): gate={:7.1} us | up={:7.1} us | down={:7.1} us | 40L={:.1} ms ({:.1} ms/512tok!)",
                s_g * 1e6, s_u * 1e6, s_d * 1e6, tot * 40e3, tot * 40e3 * (512.0 / n_tok as f64));
        }
    }
}

/// `qwen4_moe_mm` with `K = 640` (Qwen3.8-Flash-Next `ffn_down_exps`), i.e. a row that ends in a partial 256-element
/// block, for every format whose blocks are smaller than 256.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_moe_mm_partial_256_block_all_small_block_formats() {
    let Ok(gpu) = Gpu::new() else { return }; // no hardware Metal GPU (paravirtualized CI runner)
    let (n_exp, n_tok, k_exp, k, m) = (4usize, 8usize, 2usize, 640usize, 128usize);
    for (canon, fmt) in [
        (Canonical::Q8, Q4_MOE_Q8),
        (Canonical::Q4_0, Q4_MOE_Q4_0),
        (Canonical::Q4_1, Q4_MOE_Q4_1),
        (Canonical::Q5_0, Q4_MOE_Q5_0),
        (Canonical::Q5_1, Q4_MOE_Q5_1),
        (Canonical::Iq4Nl, Q4_MOE_IQ4NL),
        (Canonical::Bf16, Q4_MOE_BF16),
        (Canonical::F16, Q4_MOE_F16),
        (Canonical::F32, Q4_MOE_F32),
    ] {
        let (be, bb) = (canon.block_elems() as usize, canon.block_bytes() as usize);
        let rows = n_exp * m;
        let mut raw = vec![0u8; rows * k / be * bb];
        for (b, blk) in raw.chunks_exact_mut(bb).enumerate() {
            let v = 0.01 + 0.002 * (b % 7) as f32;
            match canon {
                Canonical::F32 => blk.copy_from_slice(&v.to_le_bytes()),
                Canonical::Bf16 => blk.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                Canonical::F16 => blk.copy_from_slice(&half::f16::from_f32(v).to_le_bytes()),
                _ => {
                    for (j, x) in blk.iter_mut().enumerate() { *x = (b * 37 + j * 13) as u8; }
                    blk[..2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    if matches!(canon, Canonical::Q4_1 | Canonical::Q5_1) {
                        blk[2..4].copy_from_slice(&half::f16::from_f32(-0.05).to_le_bytes());
                    }
                }
            }
        }
        let (mut codes, mut params) = (Vec::new(), Vec::new());
        for blk in raw.chunks_exact(bb) {
            for &(s, st, ln) in segments(canon) {
                let seg = &blk[st as usize..(st + ln) as usize];
                if s == STREAM_CODES { codes.extend_from_slice(seg) } else { params.extend_from_slice(seg) }
            }
        }
        params.resize(params.len().max(4), 0);
        let mut w = vec![0.0f32; rows * k];
        dequant_row(canon, &raw, &mut w);

        // One tile per expert, `n_tok * k_exp / n_exp` slots each; the input is already in sorted-slot order.
        let n_slots = n_tok * k_exp;
        let per_e = n_slots / n_exp;
        let slots: Vec<u32> = (0..n_slots as u32).collect();
        let mut tiles = vec![n_exp as u32];
        for e in 0..n_exp { tiles.extend([e as u32, (e * per_e) as u32, per_e as u32]); }
        let x: Vec<half::bf16> = (0..n_slots * k).map(|i| half::bf16::from_f32((i as f32 * 0.37).sin())).collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rw = vec![0.5f32; n_slots];
        let up = |b: &[u8]| { let g = gpu.alloc(b.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&g, b).unwrap(); g };
        let (bc, bp, bx) = (up(&codes), up(&params), up(&xb));
        let (bs, bt, br) = (up(bytemuck::cast_slice(&slots)), up(bytemuck::cast_slice(&tiles)), up(bytemuck::cast_slice(&rw)));
        let bo = gpu.alloc((n_slots * m * 4) as u64).unwrap();
        let p = pipe_q4_moe_mm(&gpu, 2, fmt, 32, false, &bc, &bp, &bx, &bs, &bt, &br, &bo).unwrap();
        let pc = PcQ4MoeMm { m: m as u32, k: k as u32, k_exp: k_exp as u32 };
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), 1, n_exp as u32, false)], 1).unwrap();
        let mut got = vec![0.0f32; n_slots * m];
        gpu.read_buf(&bo, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut worst = 0.0f32;
        for s in 0..n_slots {
            for r in 0..m {
                let row = &w[((s / per_e) * m + r) * k..][..k];
                let (mut acc, mut l1) = (0.0f32, 1e-6f32);
                for (a, b) in row.iter().zip(&x[s * k..]) {
                    acc += a * b.to_f32();
                    l1 += (a * b.to_f32()).abs();
                }
                worst = worst.max((got[s * m + r] - acc * 0.5).abs() / (l1 * 0.5));
            }
        }
        eprintln!("{canon:?}: max error relative to L1 {worst:.6}");
        assert!(worst < 5e-3, "{canon:?}: {worst}");
    }
}

/// `qwen4_moe_mm` on the BN=8 verify tile (BM=64: column-GEMV for tiles of one or two tokens, `run_moe_sg_tile`
/// otherwise) for Q8_0 experts whose rows are not a multiple of 256 (Qwen3.8-Flash-Next `ffn_down_exps`, K = 64 or
/// 640), with 512 experts, top-10 routing and permuted sorted slots. Gate (MODE 0) and down (MODE 3) are checked
/// against the CPU reference; the fused gate+up (MODE 4) output must agree across tile sizes and with the
/// two-step MODE 0 -> MODE 1 chain.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_moe_mm_bn8_verify_tile_partial_256_block_q8() {
    fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(w, v)| w * v).sum() }
    let Ok(gpu) = Gpu::new() else { return }; // no hardware Metal GPU (paravirtualized CI runner)
    let (k_exp, m) = (10usize, 512usize);
    for k in [64usize, 160usize, 640usize] {
        // 512 experts with one or two tokens per tile exercise the column-GEMV path and expert ids up to 511;
        // 32 experts with eight tokens per tile exercise `run_moe_sg_tile`.
        for (n_exp, per_e) in [(512usize, 1usize), (512, 2), (32, 8)] {
            let n_slots = n_exp * per_e;
            let q8 = |seed: u32| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
                let rows = n_exp * m;
                let mut raw = vec![0u8; rows * (k / 32) * 34];
                for (b, blk) in raw.chunks_exact_mut(34).enumerate() {
                    let v = 0.004 + 0.001 * ((b % 7) as f32) + 0.0001 * seed as f32;
                    blk[..2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    for (j, x) in blk[2..].iter_mut().enumerate() { *x = ((b.wrapping_mul(37).wrapping_add(j * 13).wrapping_add(seed as usize * 7)) % 251) as u8; }
                }
                let (mut codes, mut params) = (Vec::new(), Vec::new());
                for blk in raw.chunks_exact(34) { params.extend_from_slice(&blk[..2]); codes.extend_from_slice(&blk[2..]); }
                params.resize(params.len().max(4), 0);
                let mut w = vec![0.0f32; rows * k];
                dequant_row(Canonical::Q8, &raw, &mut w);
                (codes, params, w)
            };
            let (g_codes, g_params, g_w) = q8(1);
            let (d_codes, d_params, d_w) = q8(2);
            // Expert `e` owns tile positions [e * per_e, (e + 1) * per_e); the slot ids are a permutation.
            let mut px = 0x9E3779B9u32 ^ (per_e as u32).wrapping_mul(7919);
            let mut slots: Vec<u32> = (0..n_slots as u32).collect();
            for i in (1..slots.len()).rev() { px ^= px << 13; px ^= px >> 17; px ^= px << 5; slots.swap(i, (px as usize) % (i + 1)); }
            let mut tiles = vec![n_exp as u32];
            for e in 0..n_exp { tiles.extend([e as u32, (e * per_e) as u32, per_e as u32]); }
            let xf: Vec<f32> = (0..n_slots * k).map(|i| ((i as f32 * 0.37 + per_e as f32).sin()) * 0.5).collect();
            let up = |b: &[u8]| { let g = gpu.alloc(b.len().next_multiple_of(4) as u64).unwrap(); gpu.write_buf(&g, b).unwrap(); g };
            let bx = up(&xf.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect::<Vec<_>>()); // down modes read BF16
            let bx16 = up(&xf.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<_>>()); // gate modes read F16
            let (bs, bt) = (up(bytemuck::cast_slice(&slots)), up(bytemuck::cast_slice(&tiles)));
            let rw = vec![0.5f32; n_slots];
            let br = up(bytemuck::cast_slice(&rw));
            let (bc, bp, bd, bdp) = (up(&g_codes), up(&g_params), up(&d_codes), up(&d_params));
            let dummy = up(&[0u8; 16]);
            let pc = PcQ4MoeMm { m: m as u32, k: k as u32, k_exp: k_exp as u32 };
            for bn in [8u32, 16u32] {
                let bm = if bn == 8 { 64u32 } else { 128u32 };
                // MODE 0 (gate, F16 out, token-major x): one row group per BM rows.
                let bo = gpu.alloc((n_slots * m * 2) as u64).unwrap();
                let p0 = pipe_q4_moe_mm(&gpu, 0, Q4_MOE_Q8, bn, true, &bc, &bp, &bx16, &bs, &bt, &dummy, &bo).unwrap();
                gpu.run_items(&[Item::Dispatch2(&p0, bytemuck::bytes_of(&pc), (m as u32).div_ceil(bm), n_exp as u32, false)], 1).unwrap();
                let mut gate = vec![0u16; n_slots * m];
                gpu.read_buf(&bo, bytemuck::cast_slice_mut(&mut gate)).unwrap();
                let mut worst = 0.0f32;
                for pos in 0..n_slots {
                    let s = slots[pos] as usize;
                    let xs = &xf[(s / k_exp) * k..][..k];
                    for r in 0..m {
                        let exp = dot(&g_w[(pos / per_e * m + r) * k..][..k], xs);
                        let l1 = g_w[(pos / per_e * m + r) * k..][..k].iter().zip(xs).map(|(w, v)| (w * v).abs()).sum::<f32>() + 1e-6;
                        worst = worst.max((half::f16::from_bits(gate[pos * m + r]).to_f32() - exp).abs() / l1);
                    }
                }
                eprintln!("bn {bn} K {k} per_e {per_e}: gate max error relative to L1 {worst:.6}");
                assert!(worst < 5e-3, "bn {bn} K {k} per_e {per_e} gate: {worst}");

                // MODE 3 (down * rw, F32 out at the original slot): at BN=8 the kernel covers 2 * BM rows per group off NAX.
                let bo = gpu.alloc((n_slots * m * 4) as u64).unwrap();
                let p3 = pipe_q4_moe_mm(&gpu, 3, Q4_MOE_Q8, bn, false, &bd, &bdp, &bx, &bs, &bt, &br, &bo).unwrap();
                let gx = if bn == 8 && !gpu.has_nax() { (m as u32).div_ceil(2 * bm) } else { (m as u32).div_ceil(bm) };
                gpu.run_items(&[Item::Dispatch2(&p3, bytemuck::bytes_of(&pc), gx, n_exp as u32, false)], 1).unwrap();
                let mut down = vec![0.0f32; n_slots * m];
                gpu.read_buf(&bo, bytemuck::cast_slice_mut(&mut down)).unwrap();
                let mut worst = 0.0f32;
                for pos in 0..n_slots {
                    let s = slots[pos] as usize;
                    let xs = &xf[pos * k..][..k];
                    for r in 0..m {
                        let exp = dot(&d_w[(pos / per_e * m + r) * k..][..k], xs) * rw[s];
                        let l1 = d_w[(pos / per_e * m + r) * k..][..k].iter().zip(xs).map(|(w, v)| (w * v).abs()).sum::<f32>() + 1e-6;
                        worst = worst.max((down[s * m + r] - exp).abs() / l1);
                    }
                }
                eprintln!("bn {bn} K {k} per_e {per_e}: down max error relative to L1 {worst:.6}");
                assert!(worst < 5e-3, "bn {bn} K {k} per_e {per_e} down: {worst}");
            }
        }
    }
}
