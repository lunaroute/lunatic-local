//! GPU-vs-CPU parity tests for Task 2 unified Qwen 3.5 / Qwen 3.6 kernel generalizations:
//! - Q4_MM_IQ4XS (`qwen4_mm.comp` FMT=8)
//! - Q4_MOE_Q6K & Q4_MOE_Q8 (`qwen4_moe_mm.comp` FMT=4,5)
//! - Batched `gl_WorkGroupID.y` fallback in `gemv.comp` (IQ4_NL, Q3_K, IQ3_S)
//! - Dynamic-GQA Split-K XMX dense decode (`qwen4_qsa_dec_xmx.comp`) across 4:1, 6:1, 8:1, 16:1
//! - Q4_OP_RMS_NORM_Q, PF_OP_RMS_NORM_F16, fused gate_up SwiGLU, and silu(z) GDN norm gate.

use kernels::qwen4::*;
use quant::{dequant_row, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Gpu, Item};

fn quant_q8_row(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut codes = Vec::with_capacity(x.len());
    let mut params = Vec::with_capacity(x.len() / 32 * 2);
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        params.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for &v in blk {
            codes.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    (codes, params)
}

fn repack_canon_rows(canon: Canonical, rows: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = (((i * 37 + seed * 13 + 5) ^ (i >> 3)) & 0xFF) as u8;
    }
    // Keep fp16 scales finite & reasonable (~0.02..0.25) so synthetic weights have realistic scale
    let f16_small = |idx: usize, scale: f32| half::f16::from_f32(scale * (1.0 + ((idx % 7) as f32) * 0.25)).to_bits().to_le_bytes();
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            match canon {
                Canonical::Iq4Xs => { raw[off..off + 2].copy_from_slice(&f16_small(r * nb + b, 0.0002)); }
                Canonical::Iq4Nl | Canonical::Q8 | Canonical::Q4_0 | Canonical::Q5_0 => {
                    raw[off..off + 2].copy_from_slice(&f16_small(r * nb + b, 0.002));
                }
                Canonical::Q4_1 | Canonical::Q5_1 => {
                    raw[off..off + 2].copy_from_slice(&f16_small(r * nb + b, 0.002));
                    raw[off + 2..off + 4].copy_from_slice(&f16_small(r * nb + b + 3, 0.002));
                }
                Canonical::Iq1S | Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S | Canonical::Iq3S | Canonical::Iq3Xxs => {
                    raw[off..off + 2].copy_from_slice(&f16_small(r * nb + b, 0.001));
                }
                Canonical::Iq1M => {
                    let d_bits = half::f16::from_f32(0.002).to_bits();
                    for si in 0..4 {
                        let lo12 = u16::from_le_bytes([raw[off + 48 + si * 2], raw[off + 49 + si * 2]]) & 0x0FFF;
                        let w = lo12 | (((d_bits >> (4 * si)) & 0xF) << 12);
                        raw[off + 48 + si * 2..off + 50 + si * 2].copy_from_slice(&w.to_le_bytes());
                    }
                }
                Canonical::Q2K => {
                    raw[off + 80..off + 82].copy_from_slice(&f16_small(r * nb + b, 0.002));
                    raw[off + 82..off + 84].copy_from_slice(&f16_small(r * nb + b + 3, 0.002));
                }
                Canonical::Q6K => { raw[off + 208..off + 210].copy_from_slice(&f16_small(r * nb + b, 0.0005)); }
                Canonical::Q3K => { raw[off + 108..off + 110].copy_from_slice(&f16_small(r * nb + b, 0.002)); }
                Canonical::Q4K | Canonical::Q5K => {
                    raw[off..off + 2].copy_from_slice(&f16_small(r * nb + b, 0.002));
                    raw[off + 2..off + 4].copy_from_slice(&f16_small(r * nb + b + 3, 0.002));
                }
                Canonical::Nvfp4 => {
                    for j in 0..4 {
                        raw[off + j] = (raw[off + j] & 0x3F).max(0x10);
                    }
                }
                Canonical::Mxfp4 => {
                    raw[off] = 120u8 + ((r + b) as u8 & 0x07u8);
                }
                Canonical::Bf16 => {
                    let v = (((r * 13 + b * 7) % 31) as f32 - 15.0) * 0.01;
                    let bits = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                Canonical::F16 => {
                    let v = (((r * 11 + b * 5) % 31) as f32 - 15.0) * 0.01;
                    raw[off..off + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
                }
                Canonical::F32 => {
                    let v = (((r * 17 + b * 3) % 31) as f32 - 15.0) * 0.01;
                    raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    let segs = segments(canon);
    let cb: usize = segs.iter().filter(|s| s.0 == STREAM_CODES).map(|s| s.2 as usize).sum();
    let pb: usize = segs.iter().filter(|s| s.0 == STREAM_PARAMS).map(|s| s.2 as usize).sum();
    let mut codes = Vec::with_capacity(rows * nb * cb);
    let mut params = Vec::with_capacity(rows * nb * pb);
    for blk in raw.chunks_exact(bb) {
        for &(stream, src, len) in segs {
            let (src, len) = (src as usize, len as usize);
            if stream == STREAM_CODES {
                codes.extend_from_slice(&blk[src..src + len]);
            } else {
                params.extend_from_slice(&blk[src..src + len]);
            }
        }
    }
    let mut w_f32 = vec![0.0f32; rows * k];
    for r in 0..rows {
        dequant_row(canon, &raw[r * nb * bb..(r + 1) * nb * bb], &mut w_f32[r * k..(r + 1) * k]);
    }
    (codes, params, w_f32)
}

#[test]
fn wave32_fixed_width_gemv_and_iq4_tail() {
    let Ok(gpu) = Gpu::new() else { return; };
    if !use_qsa_wave32(&gpu) { return; }
    let upload = |bytes: &[u8]| {
        let b = gpu.alloc(bytes.len() as u64).unwrap();
        gpu.write_buf(&b, bytes).unwrap();
        b
    };
    // Widths include fewer than four blocks and a final half-wave of blocks.
    for blocks in [2u32, 10, 16] {
        let k = blocks as usize * 256;
        let rows = 24usize;
        let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.037).sin()).collect();
        let (q, s) = quant::quantize_acts(&x);
        let bq = upload(bytemuck::cast_slice(&q));
        let bs = upload(bytemuck::cast_slice(&s));
        for canon in [Canonical::Iq4Xs, Canonical::Q5K, Canonical::Q6K] {
            let (codes, params, _) = repack_canon_rows(canon, rows, k, 11);
            let bc = upload(&codes);
            let bp = upload(&params);
            let out = gpu.alloc((rows * 4) as u64).unwrap();
            let bufs = [&bc, &bp, &bq, &bs, &out];
            let pipe = if canon == Canonical::Iq4Xs {
                gpu.new_pipe(kernels::L4T_SPV, &bufs, 8, 256, &[(1, blocks)])
            } else {
                kernels::inkling::pipe_kq_single(&gpu, canon, k as u32, bufs)
            }.unwrap();
            let pc = kernels::PcL4t { n_rows: rows as u32, n_blocks: blocks };
            gpu.run_items(&[Item::Dispatch(&pipe, bytemuck::bytes_of(&pc), rows as u32 / 8)], 1).unwrap();
            let mut got = vec![0.0f32; rows];
            gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got)).unwrap();
            let expected = quant::gemv_ref(canon, &codes, &params, rows as u64, k as u64, &x);
            for (a, b) in got.iter().zip(expected) {
                assert!((a-b).abs() < 0.002 + b.abs() * 0.0001, "{canon:?} K={k}: {a} != {b}");
            }
        }
    }
}

#[test]
fn qwen35_xmx_mm_moe_gqa_and_ops_parity() {
    let Ok(gpu) = Gpu::new() else { return; };
    if !gpu.coopmat.supported {
        return;
    }
    let dummy = gpu.alloc(64).unwrap();

    // 1. Q4_MM_IQ4XS (FMT=8) dense XMX GEMM parity
    {
        let (m, n, k) = (128usize, 77usize, 512usize);
        let (codes, params, w_f32) = repack_canon_rows(Canonical::Iq4Xs, m, k, 1);
        let x: Vec<f32> = (0..n * k).map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let b_c = gpu.alloc(codes.len() as u64).unwrap();
        let b_p = gpu.alloc(params.len() as u64).unwrap();
        let b_x = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
        let b_y = gpu.alloc((n * m * 4) as u64).unwrap();
        gpu.write_buf(&b_c, &codes).unwrap();
        gpu.write_buf(&b_p, &params).unwrap();
        gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16)).unwrap();
        let pipe = pipe_q4_mm(&gpu, Q4_MM_IQ4XS, true, 0, 64, 64, &b_c, &b_p, &b_x, &b_y, &dummy, &dummy).unwrap();
        let pc = PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
        gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), (m as u32).div_ceil(64), (n as u32).div_ceil(64), 1, false)], 1).unwrap();
        let mut got = vec![0.0f32; n * m];
        gpu.read_buf(&b_y, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_err = 0.0f32;
        for t in 0..n {
            for r in 0..m {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    ref_v += w_f32[r * k + j] as f64 * half::f16::from_bits(x_f16[t * k + j]).to_f32() as f64;
                }
                max_err = max_err.max((ref_v as f32 - got[t * m + r]).abs());
            }
        }
        eprintln!("Q4_MM_IQ4XS max_abs={max_err:.6}");
        assert!(max_err < 2e-2, "Q4_MM_IQ4XS err {max_err}");
    }

    // 2. Q4_MOE_Q6K (FMT=4), Q4_MOE_Q8 (FMT=5), and Q4_MOE_IQ3S (FMT=6) grouped XMX MoE GEMM parity
    let tab_u32 = kernels::tables_u32();
    let b_tab_moe = gpu.alloc((tab_u32.len() * 4) as u64).unwrap();
    gpu.write_buf(&b_tab_moe, bytemuck::cast_slice(&tab_u32)).unwrap();
    for (name, canon, fmt) in [
        ("Q4_MOE_Q6K", Canonical::Q6K, Q4_MOE_Q6K),
        ("Q4_MOE_Q8", Canonical::Q8, Q4_MOE_Q8),
        ("Q4_MOE_IQ3S", Canonical::Iq3S, Q4_MOE_IQ3S),
        ("Q4_MOE_Q3K", Canonical::Q3K, Q4_MOE_Q3K),
    ] {
        let (n_exp, m, k, n_tok, k_exp) = (4usize, 128usize, 256usize, 6usize, 2usize);
        let (codes, params, w_f32) = repack_canon_rows(canon, n_exp * m, k, fmt as usize + 7);
        let x: Vec<f32> = (0..n_tok * k).map(|i| (((i * 29 + 5) % 61) as f32 - 30.0) * 0.02).collect();
        let x_f16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let exp_ids: Vec<u32> = (0..n_tok * k_exp).map(|s| (s % n_exp) as u32).collect();
        let b_c = gpu.alloc(codes.len() as u64).unwrap();
        let b_p = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
        let b_x = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
        let b_eids = gpu.alloc((exp_ids.len() * 4) as u64).unwrap();
        let b_sslots = gpu.alloc((exp_ids.len() * 4) as u64).unwrap();
        let b_inv = gpu.alloc((exp_ids.len() * 4) as u64).unwrap();
        let b_ttab = gpu.alloc(1024).unwrap();
        let b_out = gpu.alloc((n_tok * k_exp * m * 4) as u64).unwrap();
        gpu.write_buf(&b_c, &codes).unwrap();
        let mut p_pad = params.clone();
        p_pad.resize(p_pad.len().next_multiple_of(4), 0);
        gpu.write_buf(&b_p, &p_pad).unwrap();
        gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16)).unwrap();
        gpu.write_buf(&b_eids, bytemuck::cast_slice(&exp_ids)).unwrap();
        let p_sort = pipe_q4_pf_op(&gpu, PF_OP_MOE_SORT_TILES, &b_eids, &b_sslots, &b_inv, &b_ttab, &dummy, &dummy).unwrap();
        let p_mm = pipe_q4_moe_mm_ws(&gpu, 0, fmt, 32, false, &b_c, &b_p, &b_x, &b_sslots, &b_ttab, &dummy, &b_out, &b_tab_moe).unwrap();
        let push_sort = q4_op_push(PF_OP_MOE_SORT_TILES, (n_tok * k_exp) as u32, n_exp as u32, 32, 0, 0, 0.0, 0.0);
        let pc_mm = PcQ4MoeMm { m: m as u32, k: k as u32, k_exp: k_exp as u32 };
        gpu.run_items(&[
            Item::Dispatch3(&p_sort, &push_sort, 1, 1, 1, false),
            Item::Dispatch3(&p_mm, bytemuck::bytes_of(&pc_mm), (m as u32).div_ceil(128), (n_exp + 2) as u32, 1, true),
        ], 1).unwrap();
        let mut sslots = vec![0u32; n_tok * k_exp];
        let mut got = vec![0u16; n_tok * k_exp * m];
        gpu.read_buf(&b_sslots, bytemuck::cast_slice_mut(&mut sslots)).unwrap();
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_err = 0.0f32;
        for (si, &orig_slot) in sslots.iter().enumerate() {
            let tok = orig_slot as usize / k_exp;
            let eid = exp_ids[orig_slot as usize] as usize;
            for r in 0..m {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    ref_v += w_f32[(eid * m + r) * k + j] as f64 * half::f16::from_bits(x_f16[tok * k + j]).to_f32() as f64;
                }
                let got_f = half::f16::from_bits(got[si * m + r]).to_f32();
                max_err = max_err.max((ref_v as f32 - got_f).abs());
            }
        }
        eprintln!("{name} max_abs={max_err:.6}");
        assert!(max_err < 2e-2, "{name} err {max_err}");
    }

    // 2b. Decode `gemv_id_misc.comp` parity for MISC_IQ3_S (8), MISC_Q3_K (9), and MISC_Q5_K (4, n_blocks=2!)
    for (name, canon, fmt) in [
        ("MISC_IQ3_S", Canonical::Iq3S, kernels::inkling::MISC_IQ3_S),
        ("MISC_Q3_K", Canonical::Q3K, kernels::inkling::MISC_Q3_K),
        ("MISC_Q5_K", Canonical::Q5K, kernels::inkling::MISC_Q5_K),
    ] {
        let (n_exp, rows, k) = (4usize, 64usize, 512usize);
        let (codes, params, w_f32) = repack_canon_rows(canon, n_exp * rows, k, fmt as usize + 31);
        let x: Vec<f32> = (0..k).map(|i| (((i * 23 + 7) % 67) as f32 - 33.0) * 0.03).collect();
        let (q8_raw, sa_raw) = quant::quantize_acts(&x);
        let ids: Vec<u32> = vec![2u32, 0u32];
        let rw: Vec<f32> = vec![0.6f32, 0.4f32];
        let b_c = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        let mut p_pad = params.clone();
        p_pad.resize(p_pad.len().next_multiple_of(4).max(4), 0);
        let b_p = gpu.alloc(p_pad.len() as u64).unwrap();
        let b_q8 = gpu.alloc(q8_raw.len() as u64).unwrap();
        let b_sa = gpu.alloc((sa_raw.len() * 4) as u64).unwrap();
        let b_ids = gpu.alloc(8).unwrap();
        let b_rw = gpu.alloc(8).unwrap();
        let b_out = gpu.alloc((2 * rows * 4) as u64).unwrap();
        gpu.write_buf(&b_c, &codes).unwrap();
        gpu.write_buf(&b_p, &p_pad).unwrap();
        gpu.write_buf(&b_q8, bytemuck::cast_slice(&q8_raw)).unwrap();
        gpu.write_buf(&b_sa, bytemuck::cast_slice(&sa_raw)).unwrap();
        gpu.write_buf(&b_ids, bytemuck::cast_slice(&ids)).unwrap();
        gpu.write_buf(&b_rw, bytemuck::cast_slice(&rw)).unwrap();
        let p = kernels::inkling::pipe_id_misc_m_tab(&gpu, fmt, 1, &b_c, &b_p, &b_q8, &b_sa, &b_ids, &b_rw, &b_out, &b_tab_moe).unwrap();
        let pc = kernels::inkling::PcIdMisc { n_rows: rows as u32, n_blocks: (k / 256) as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 2, 1, false)], 1).unwrap();
        let mut got = vec![0.0f32; 2 * rows];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_err = 0.0f32;
        for (slot, &eid) in ids.iter().enumerate() {
            for r in 0..rows {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    let xq = q8_raw[j] as f64 * sa_raw[j / 32] as f64;
                    ref_v += w_f32[(eid as usize * rows + r) * k + j] as f64 * xq;
                }
                max_err = max_err.max((ref_v as f32 - got[slot * rows + r]).abs());
            }
        }
        eprintln!("{name} (gemv_id_misc M=1) max_abs={max_err:.6}");
        assert!(max_err < 2e-3, "{name} err {max_err}");
    }

    // 3. Batched `gemv.comp` (gl_WorkGroupID.y = tok) across ALL 23 canonical formats!
    for canon in [
        Canonical::F32, Canonical::F16, Canonical::Bf16,
        Canonical::Q4_0, Canonical::Q4_1, Canonical::Q5_0, Canonical::Q5_1, Canonical::Q8,
        Canonical::Q2K, Canonical::Q3K, Canonical::Q4K, Canonical::Q5K, Canonical::Q6K,
        Canonical::Iq1S, Canonical::Iq1M, Canonical::Iq2Xxs, Canonical::Iq2Xs, Canonical::Iq2S,
        Canonical::Iq3Xxs, Canonical::Iq3S, Canonical::Iq4Nl, Canonical::Iq4Xs, Canonical::Nvfp4,
    ] {
        let (rows, k, n_tok) = (64usize, 256usize, 5usize);
        let (codes, params, w_f32) = repack_canon_rows(canon, rows, k, 19);
        let x: Vec<f32> = (0..n_tok * k).map(|i| (((i * 11 + 7) % 59) as f32 - 29.0) * 0.03).collect();
        let b_c = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        let mut p_pad = params.clone();
        p_pad.resize(p_pad.len().next_multiple_of(4).max(4), 0);
        let b_p = gpu.alloc(p_pad.len() as u64).unwrap();
        let b_x = gpu.alloc((x.len() * 4) as u64).unwrap();
        let b_o = gpu.alloc((n_tok * rows * 4) as u64).unwrap();
        let tab = kernels::tables_u32();
        let b_tab = gpu.alloc((tab.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_c, &codes).unwrap();
        gpu.write_buf(&b_p, &p_pad).unwrap();
        gpu.write_buf(&b_x, bytemuck::cast_slice(&x)).unwrap();
        gpu.write_buf(&b_tab, bytemuck::cast_slice(&tab)).unwrap();
        let (pipe, push, gx) = kernels::gemv_generic_pipe(&gpu, canon, rows as u32, k as u32, &b_c, &b_p, &b_x, &b_o, &dummy, &dummy, &b_tab).unwrap();
        gpu.run_items(&[Item::Dispatch3(&pipe, &push, gx, n_tok as u32, 1, false)], 1).unwrap();
        let mut got = vec![0.0f32; n_tok * rows];
        gpu.read_buf(&b_o, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let mut max_err = 0.0f32;
        for t in 0..n_tok {
            for r in 0..rows {
                let mut ref_v = 0.0f64;
                for j in 0..k { ref_v += w_f32[r * k + j] as f64 * x[t * k + j] as f64; }
                max_err = max_err.max((ref_v as f32 - got[t * rows + r]).abs());
            }
        }
        eprintln!("gemv.comp batched {canon:?} (gy={n_tok}) max_abs={max_err:.6}");
        assert!(max_err < 2e-3, "gemv batched {canon:?} err {max_err}");
    }

    // 4. Dense split-K decode for 4:1, 6:1, 8:1, 16:1 GQA. Exercise inactive
    // splits and a non-divisible sequence filling all 32 splits on Wave32.
    let mut cases = vec![(8usize, 2usize, 45usize), (24, 4, 45), (16, 2, 45), (32, 2, 45)];
    if use_qsa_wave32(&gpu) {
        cases.extend([(8, 2, 1), (24, 4, 1027)]);
    }
    for (nh, nkv, seq_len) in cases {
        let sk = if use_qsa_wave32(&gpu) { 32usize } else { 4 };
        let (hd, ctx) = (256usize, seq_len.max(128));
        let scale = (hd as f32).sqrt().recip();
        let q: Vec<f32> = (0..nh * hd).map(|i| (((i * 13 + 5) % 83) as f32 - 41.0) * 0.03).collect();
        let gate: Vec<f32> = (0..nh * hd).map(|i| (((i * 7 + 2) % 41) as f32 - 20.0) * 0.05).collect();
        let k_all: Vec<f32> = (0..seq_len * nkv * hd).map(|i| (((i * 17 + 11) % 79) as f32 - 39.0) * 0.03).collect();
        let v_all: Vec<f32> = (0..seq_len * nkv * hd).map(|i| (((i * 23 + 3) % 71) as f32 - 35.0) * 0.03).collect();

        // Pack KV in Q8_0 format (68 u32/head = 4 u32 f16 scales + 64 u32 int8 codes)
        let head_u32 = 68usize;
        let slot_stride = 2 * nkv * head_u32;
        let mut kv_u32 = vec![0u32; ctx * slot_stride];
        for p in 0..seq_len {
            for kh in 0..nkv {
                for (is_v, src_all) in [(0usize, &k_all), (1usize, &v_all)] {
                    let row = &src_all[(p * nkv + kh) * hd..(p * nkv + kh + 1) * hd];
                    let (codes, params) = quant_q8_row(row);
                    let base = p * slot_stride + (is_v * nkv + kh) * head_u32;
                    let p_u32: &[u32] = bytemuck::cast_slice(&params);
                    let c_u32: &[u32] = bytemuck::cast_slice(&codes);
                    kv_u32[base..base + 4].copy_from_slice(p_u32);
                    kv_u32[base + 4..base + 68].copy_from_slice(c_u32);
                }
            }
        }
        let b_q = gpu.alloc((q.len() * 4) as u64).unwrap();
        let b_g = gpu.alloc((gate.len() * 4) as u64).unwrap();
        let b_kv = gpu.alloc((kv_u32.len() * 4) as u64).unwrap();
        let b_po = gpu.alloc((sk * nh * hd * 4) as u64).unwrap();
        let b_pml = gpu.alloc((sk * nh * 2 * 4) as u64).unwrap();
        let b_oq8 = gpu.alloc((nh * hd) as u64).unwrap();
        let b_osa = gpu.alloc((nh * (hd / 32) * 4) as u64).unwrap();
        // Split-K attention reads the mode in frame[6] even for a single slot.
        let frame = [(seq_len - 1) as u32, 0, 1, 0, 0, 0, 0, 0];
        let b_fr = gpu.alloc(std::mem::size_of_val(&frame) as u64).unwrap();
        gpu.write_buf(&b_q, bytemuck::cast_slice(&q)).unwrap();
        gpu.write_buf(&b_g, bytemuck::cast_slice(&gate)).unwrap();
        gpu.write_buf(&b_kv, bytemuck::cast_slice(&kv_u32)).unwrap();
        gpu.write_buf(&b_fr, bytemuck::cast_slice(&frame)).unwrap();

        let p0 = pipe_q4_qsa_dec_xmx(&gpu, 0, true, &b_q, &b_kv, &dummy, &b_po, &b_pml, &b_fr).unwrap();
        let p1 = pipe_q4_qsa_dec_xmx(&gpu, 1, true, &b_g, &b_po, &b_pml, &b_oq8, &b_osa, &b_fr).unwrap();
        let pc = PcQ4QsaDecXmx { layer: 0, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, top_blk: 0x7FFF_FFFF, split_k: sk as u32, scale };
        let gqa = nh / nkv;
        let q_blks = gqa.div_ceil(8);
        gpu.run_items(&[
            Item::Dispatch3(&p0, bytemuck::bytes_of(&pc), sk as u32, (nkv * q_blks) as u32, 1, false),
            Item::Dispatch3(&p1, bytemuck::bytes_of(&pc), nh as u32, 1, 1, true),
        ], 1).unwrap();
        let mut oq8 = vec![0i8; nh * hd];
        let mut osa = vec![0.0f32; nh * (hd / 32)];
        gpu.read_buf(&b_oq8, bytemuck::cast_slice_mut(&mut oq8)).unwrap();
        gpu.read_buf(&b_osa, bytemuck::cast_slice_mut(&mut osa)).unwrap();

        let mut max_err = 0.0f32;
        for h in 0..nh {
            let kh = h / gqa;
            let mut sc = vec![0.0f64; seq_len];
            let mut mx = f64::NEG_INFINITY;
            for p in 0..seq_len {
                let mut d = 0.0f64;
                for j in 0..hd { d += q[h * hd + j] as f64 * k_all[(p * nkv + kh) * hd + j] as f64; }
                sc[p] = d * scale as f64;
                mx = mx.max(sc[p]);
            }
            let mut denom = 0.0f64;
            for s in &mut sc { *s = (*s - mx).exp(); denom += *s; }
            for j in 0..hd {
                let mut acc = 0.0f64;
                for p in 0..seq_len { acc += (sc[p] / denom) * v_all[(p * nkv + kh) * hd + j] as f64; }
                let gsig = 1.0 / (1.0 + (-gate[h * hd + j]).exp());
                let ref_v = acc as f32 * gsig;
                let got_v = oq8[h * hd + j] as f32 * osa[h * (hd / 32) + j / 32];
                assert!(got_v.is_finite(), "non-finite attention output at head {h}, channel {j}");
                max_err = max_err.max((ref_v - got_v).abs());
            }
        }
        eprintln!("qwen4_qsa_dec_xmx GQA {nh}/{nkv} ({gqa}:1) KV_Q8 max_abs={max_err:.6}");
        assert!(max_err < 2e-2, "GQA {nh}/{nkv} err {max_err}");

        // Finding #3: non-XMX fallback `QSA_OP_ATTN_GATE_Q` must match CPU & mirror f32 output into b1f (gate) when top_blk=0x7FFFFFFF!
        if nh == 8 && nkv == 2 {
            let b_g_fb = gpu.alloc((gate.len() * 4) as u64).unwrap();
            gpu.write_buf(&b_g_fb, bytemuck::cast_slice(&gate)).unwrap();
            let p_fb = pipe_q4_qsa_kv(&gpu, QSA_OP_ATTN_GATE_Q, 1, true, &b_q, &b_g_fb, &b_kv, &dummy, &dummy, &b_fr, &b_oq8, &b_osa).unwrap();
            let pc_fb = PcQ4Qsa { op: QSA_OP_ATTN_GATE_Q, layer: 0, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, hd: hd as u32, n_rot: 64, top_blk: 0x7FFF_FFFF, f0: scale, f1: 1e7 };
            gpu.run_items(&[Item::Dispatch3(&p_fb, bytemuck::bytes_of(&pc_fb), nh as u32, 1, 1, false)], 1).unwrap();
            let mut got_f32 = vec![0.0f32; nh * hd];
            gpu.read_buf(&b_g_fb, bytemuck::cast_slice_mut(&mut got_f32)).unwrap();
            let mut max_fb_err = 0.0f32;
            for h in 0..nh {
                let kh = h / gqa;
                let mut sc = vec![0.0f64; seq_len];
                let mut mx = f64::NEG_INFINITY;
                for p in 0..seq_len {
                    let mut d = 0.0f64;
                    for j in 0..hd { d += q[h * hd + j] as f64 * k_all[(p * nkv + kh) * hd + j] as f64; }
                    sc[p] = d * scale as f64;
                    mx = mx.max(sc[p]);
                }
                let mut denom = 0.0f64;
                for s in &mut sc { *s = (*s - mx).exp(); denom += *s; }
                for j in 0..hd {
                    let mut acc = 0.0f64;
                    for p in 0..seq_len { acc += (sc[p] / denom) * v_all[(p * nkv + kh) * hd + j] as f64; }
                    let ref_v = acc as f32 / (1.0 + (-gate[h * hd + j]).exp());
                    max_fb_err = max_fb_err.max((ref_v - got_f32[h * hd + j]).abs());
                }
            }
            assert!(max_fb_err < 2e-2, "QSA_OP_ATTN_GATE_Q non-XMX fallback f32 mirror err {max_fb_err}");
        }
    }

    // 5. Q4_OP_RMS_NORM_Q, PF_OP_RMS_NORM_F16, fused gate_up SwiGLU, and silu(z) GDN norm gate
    {
        let (e, n_tok) = (256usize, 4usize);
        let h_in: Vec<f32> = (0..n_tok * e).map(|i| ((i as f32) * 0.07).sin()).collect();
        let sub_in: Vec<f32> = (0..n_tok * e).map(|i| ((i as f32) * 0.11).cos() * 0.3).collect();
        let nw: Vec<f32> = (0..e).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
        let b_h = gpu.alloc((h_in.len() * 4) as u64).unwrap();
        let b_sub = gpu.alloc((sub_in.len() * 4) as u64).unwrap();
        let b_nw = gpu.alloc((nw.len() * 4) as u64).unwrap();
        let b_f32 = gpu.alloc((h_in.len() * 4) as u64).unwrap();
        let b_f16 = gpu.alloc((h_in.len() * 2) as u64).unwrap();
        let b_q8 = gpu.alloc(h_in.len() as u64).unwrap();
        let b_sa = gpu.alloc((h_in.len() / 32 * 4) as u64).unwrap();
        gpu.write_buf(&b_h, bytemuck::cast_slice(&h_in)).unwrap();
        gpu.write_buf(&b_sub, bytemuck::cast_slice(&sub_in)).unwrap();
        gpu.write_buf(&b_nw, bytemuck::cast_slice(&nw)).unwrap();

        // Decode Q4_OP_RMS_NORM_Q (with add_res=1 -> h += sub; rms_norm(h, nw) -> f32 + Q8)
        let p_dec = pipe_q4_op(&gpu, Q4_OP_RMS_NORM_Q, 1, &b_h, &b_nw, &b_f32, &b_q8, &b_sa, &b_sub).unwrap();
        let push_dec = q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, 0, 0, 1e-6, 0.0);
        gpu.run_items(&[Item::Dispatch3(&p_dec, &push_dec, 1, 1, 1, false)], 1).unwrap();
        let mut got_f32 = vec![0.0f32; e];
        gpu.read_buf(&b_f32, bytemuck::cast_slice_mut(&mut got_f32)).unwrap();
        let mut max_err = 0.0f32;
        let sum0: Vec<f32> = (0..e).map(|i| h_in[i] + sub_in[i]).collect();
        let inv0 = (sum0.iter().map(|v| v * v).sum::<f32>() / e as f32 + 1e-6).sqrt().recip();
        for i in 0..e {
            max_err = max_err.max((sum0[i] * inv0 * nw[i] - got_f32[i]).abs());
        }
        assert!(max_err < 1e-4, "Q4_OP_RMS_NORM_Q err {max_err}");

        if use_qsa_wave32(&gpu) {
            let packed = || {
                let mut codes = vec![0u8; e];
                let mut scales = vec![0u8; e / 8];
                gpu.read_buf(&b_q8, &mut codes).unwrap();
                gpu.read_buf(&b_sa, &mut scales).unwrap();
                (codes, scales)
            };
            let reference = packed();
            let sentinel = vec![0xa5; 4 * e];
            gpu.write_buf(&b_f32, &sentinel).unwrap();
            gpu.write_buf(&b_h, bytemuck::cast_slice(&h_in)).unwrap();
            gpu.write_buf(&b_q8, &vec![0; e]).unwrap();
            gpu.write_buf(&b_sa, &vec![0; e / 8]).unwrap();
            let only_q8 = q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, 1, 0, 1e-6, 0.0);
            gpu.run_items(&[Item::Dispatch3(&p_dec, &only_q8, 1, 1, 1, false)], 1).unwrap();
            assert_eq!(packed(), reference);
            let mut mirror = vec![0; 4 * e];
            gpu.read_buf(&b_f32, &mut mirror).unwrap();
            assert_eq!(mirror, sentinel);
        }

        // Prefill PF_OP_RMS_NORM_F16 (add_sub=1, write_f32=1)
        gpu.write_buf(&b_h, bytemuck::cast_slice(&h_in)).unwrap();
        let p_pf = pipe_q4_pf_op(&gpu, PF_OP_RMS_NORM_F16, &b_h, &b_sub, &b_nw, &b_f16, &b_f32, &dummy).unwrap();
        let push_pf = q4_op_push(PF_OP_RMS_NORM_F16, e as u32, 1, 1, 0, 0, 1e-6, 0.0);
        gpu.run_items(&[Item::Dispatch3(&p_pf, &push_pf, 1, n_tok as u32, 1, false)], 1).unwrap();
        let mut got_f16 = vec![0u16; n_tok * e];
        gpu.read_buf(&b_f16, bytemuck::cast_slice_mut(&mut got_f16)).unwrap();
        let mut max_pf_err = 0.0f32;
        for t in 0..n_tok {
            let s: Vec<f32> = (0..e).map(|i| h_in[t * e + i] + sub_in[t * e + i]).collect();
            let inv = (s.iter().map(|v| v * v).sum::<f32>() / e as f32 + 1e-6).sqrt().recip();
            for i in 0..e {
                let ref_v = s[i] * inv * nw[i];
                max_pf_err = max_pf_err.max((ref_v - half::f16::from_bits(got_f16[t * e + i]).to_f32()).abs());
            }
        }
        assert!(max_pf_err < 2e-3, "PF_OP_RMS_NORM_F16 err {max_pf_err}");

        // Fused gate_up SwiGLU (a2=1): b0 = [gate[n_ff] | up[n_ff]] per slot
        let nf = 128usize;
        let gu: Vec<f32> = (0..2 * 2 * nf).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b_gu = gpu.alloc((gu.len() * 4) as u64).unwrap();
        let b_mid = gpu.alloc((2 * nf * 2) as u64).unwrap();
        gpu.write_buf(&b_gu, bytemuck::cast_slice(&gu)).unwrap();
        let p_sw = pipe_q4_pf_op(&gpu, PF_OP_SWIGLU_F16, &b_gu, &dummy, &b_mid, &dummy, &dummy, &dummy).unwrap();
        let push_sw = q4_op_push(PF_OP_SWIGLU_F16, nf as u32, 0, 1, 0, 0, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch3(&p_sw, &push_sw, 1, 2, 1, false)], 1).unwrap();
        let mut got_mid = vec![0u16; 2 * nf];
        gpu.read_buf(&b_mid, bytemuck::cast_slice_mut(&mut got_mid)).unwrap();
        let mut max_sw_err = 0.0f32;
        for s in 0..2 {
            for i in 0..nf {
                let g = gu[s * 2 * nf + i];
                let u = gu[s * 2 * nf + nf + i];
                let ref_v = (g / (1.0 + (-g).exp())) * u;
                max_sw_err = max_sw_err.max((ref_v - half::f16::from_bits(got_mid[s * nf + i]).to_f32()).abs());
            }
        }
        assert!(max_sw_err < 2e-3, "PF_OP_SWIGLU_F16 fused err {max_sw_err}");

        // GDN norm gate with silu(z) (a4=1)
        let hd = 128usize;
        let z_f32: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.19).cos() * 1.5).collect();
        let z_f16: Vec<u16> = z_f32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let d_out: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.23).sin()).collect();
        let snw: Vec<f32> = (0..hd).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
        let b_d = gpu.alloc((hd * 4) as u64).unwrap();
        let b_z = gpu.alloc((hd * 2) as u64).unwrap();
        let b_snw = gpu.alloc((hd * 4) as u64).unwrap();
        let b_go = gpu.alloc((hd * 2) as u64).unwrap();
        gpu.write_buf(&b_d, bytemuck::cast_slice(&d_out)).unwrap();
        gpu.write_buf(&b_z, bytemuck::cast_slice(&z_f16)).unwrap();
        gpu.write_buf(&b_snw, bytemuck::cast_slice(&snw)).unwrap();
        let p_ng = pipe_q4_pf_op(&gpu, PF_OP_GDN_NORM_GATE_F16, &b_d, &b_z, &b_snw, &b_go, &dummy, &dummy).unwrap();
        let push_ng = q4_op_push(PF_OP_GDN_NORM_GATE_F16, hd as u32, 1, 0, hd as u32, 1, 1e-6, 0.0);
        gpu.run_items(&[Item::Dispatch3(&p_ng, &push_ng, 1, 1, 1, false)], 1).unwrap();
        let mut got_go = vec![0u16; hd];
        gpu.read_buf(&b_go, bytemuck::cast_slice_mut(&mut got_go)).unwrap();
        let inv_d = (d_out.iter().map(|v| v * v).sum::<f32>() / hd as f32 + 1e-6).sqrt().recip();
        let mut max_ng_err = 0.0f32;
        for i in 0..hd {
            let zv = half::f16::from_bits(z_f16[i]).to_f32();
            let ref_v = (d_out[i] * inv_d * snw[i]) * (zv / (1.0 + (-zv).exp()));
            max_ng_err = max_ng_err.max((ref_v - half::f16::from_bits(got_go[i]).to_f32()).abs());
        }
        assert!(max_ng_err < 2e-3, "PF_OP_GDN_NORM_GATE_F16 silu err {max_ng_err}");
        eprintln!("qwen35 rms/swiglu/gdn_silu max_abs={max_err:.6}/{max_pf_err:.6}/{max_sw_err:.6}/{max_ng_err:.6}");
    }
}
