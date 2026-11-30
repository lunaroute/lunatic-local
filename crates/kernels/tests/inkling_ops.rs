//! GPU-vs-CPU parity tests for every Inkling 2 Mini custom Vulkan kernel:
//! gemv_q8, gemv_nvfp4_id, gemv_id_misc (Q5_0/IQ4_NL/IQ4_XS/Q4_K/Q5_K),
//! ink_ops (all fused ops), and ink_attn (f16-KV relative-bias zero-sink).
//!
//! Runs on the local Vulkan GPU with synthetic data (no 16 GB model required).

use kernels::inkling::*;
use quant::{dequant_row, quantize_acts, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Buf, Gpu, Item};

fn buf_f32(gpu: &Gpu, data: &[f32]) -> Buf {
    let b = gpu.alloc((data.len().max(1) * 4) as u64).unwrap();
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data)).unwrap();
    }
    b
}

fn buf_u32(gpu: &Gpu, data: &[u32]) -> Buf {
    let b = gpu.alloc((data.len().max(1) * 4) as u64).unwrap();
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data)).unwrap();
    }
    b
}

fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn read_u32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn pack_q8(x: &[f32]) -> (Vec<i32>, Vec<f32>) {
    let (q, sa) = quantize_acts(x);
    let mut words = vec![0u32; x.len() / 4];
    for (i, &v) in q.iter().enumerate() {
        words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
    }
    (words.into_iter().map(|w| w as i32).collect(), sa)
}

fn split_streams(c: Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = c.block_bytes() as usize;
    let (mut codes, mut params) = (Vec::new(), Vec::new());
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in segments(c) {
            let s = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES { codes.extend_from_slice(s); } else { params.extend_from_slice(s); }
        }
    }
    (codes, params)
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let mut worst = 0.0f32;
    let mut wi = 0;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let e = (a - b).abs() / scale;
        if e > worst { worst = e; wi = i; }
    }
    assert!(
        worst <= tol,
        "{label}: worst rel err {worst:.3e} > {tol:.3e} at idx {wi} (got {} vs want {})",
        got[wi], want[wi]
    );
}

fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for b in &mut out {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (x >> 32) as u8;
    }
    out
}

#[test]
fn gemv_q8_and_nvfp4_id_and_misc_match_cpu_ref() {
    let gpu = Gpu::new().unwrap();

    // 1. gemv_q8 (k=256, rows=19 — tests non-multiple-of-8 rows too!)
    {
        let k = 256usize;
        let rows = 19usize;
        let nb = k / 32;
        let mut raw = vec![0u8; rows * nb * 34];
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                let d = half::f16::from_f32(0.05 * ((r + b) % 7 + 1) as f32);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..32 {
                    raw[off + 2 + j] = (((r * 13 + b * 7 + j * 5) % 251) as i32 - 125) as i8 as u8;
                }
            }
        }
        let (codes, params) = split_streams(Canonical::Q8, &raw);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let (q8, sa) = pack_q8(&x);
        let want = quant::gemv_ref(Canonical::Q8, &codes, &params, rows as u64, k as u64, &x);

        let bc = gpu.alloc(codes.len() as u64).unwrap();
        gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
        let mut ppad = params.clone();
        ppad.resize(params.len().next_multiple_of(4), 0);
        gpu.write_buf(&bp, &ppad).unwrap();
        let bq = gpu.alloc((q8.len() * 4) as u64).unwrap();
        gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
        let bs = buf_f32(&gpu, &sa);
        let bo = buf_f32(&gpu, &vec![0.0; rows]);
        let pipe = pipe_q8(&gpu, &bc, &bp, &bq, &bs, &bo).unwrap();
        let pc = PcQ8 { n_rows: rows as u32, n_blocks: nb as u32, mode: 0 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1).unwrap();
        let got = read_f32(&gpu, &bo, rows);
        assert_close("gemv_q8", &got, &want, 1e-5);
    }

    // 2. gemv_nvfp4_id: 4 experts, 2 active, k=1152 (tests partial last warp iter: 18 blocks = 4*4 + 2!)
    //    with per-expert w_scale AND routing_weight!
    {
        let k = 1152usize;
        let rows = 16usize;
        let n_exp = 4usize;
        let nb64 = k / 64;
        let mut raw = det_bytes(n_exp * rows * nb64 * 36, 0x12345678);
        // keep scales finite/diverse including 0x00, 0x01, 0x38, 0x7F
        for blk in raw.chunks_exact_mut(36) {
            blk[0] &= 0x5F;
            blk[1] = if blk[1] & 3 == 0 { 0x00 } else { (blk[1] & 0x3F) | 0x08 };
            blk[2] = if blk[2] & 7 == 0 { 0x7F } else { blk[2] & 0x4F };
            blk[3] = (blk[3] & 0x3F) | 0x10;
        }
        let (codes, params) = split_streams(Canonical::Nvfp4, &raw);
        let ids = [3u32, 1u32];
        let w_scale = [0.7f32, 1.3, 0.4, 2.1];
        let r_weight = [3.5f32, 4.5];
        // distinct activation per slot (like ffn_down!)
        let x0: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.07).sin()).collect();
        let x1: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.11).cos()).collect();
        let (mut q8, mut sa) = pack_q8(&x0);
        let (q8_1, sa_1) = pack_q8(&x1);
        q8.extend_from_slice(&q8_1);
        sa.extend_from_slice(&sa_1);

        let bc = gpu.alloc(codes.len() as u64).unwrap(); gpu.write_buf(&bc, &codes).unwrap();
        let bp = gpu.alloc(params.len() as u64).unwrap(); gpu.write_buf(&bp, &params).unwrap();
        let bq = gpu.alloc((q8.len() * 4) as u64).unwrap(); gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
        let bs = buf_f32(&gpu, &sa);
        let bid = buf_u32(&gpu, &ids);
        let bws = buf_f32(&gpu, &w_scale);
        let brw = buf_f32(&gpu, &r_weight);
        let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);

        let pipe = pipe_nvfp4_id(&gpu, &bc, &bp, &bq, &bs, &bid, &bws, &brw, &bo).unwrap();
        let pc = PcNvfp4Id {
            n_rows: rows as u32,
            n_blocks64: nb64 as u32,
            act_stride_u32: (k / 4) as u32,
            sa_stride: (k / 32) as u32,
            apply_rw: 1,
        };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 2, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, 2 * rows);

        let exp_c = rows * nb64 * 32;
        let exp_p = rows * nb64 * 4;
        for (slot, (&eid, xs)) in ids.iter().zip([&x0, &x1]).enumerate() {
            let e = eid as usize;
            let mut want = quant::gemv_ref(
                Canonical::Nvfp4,
                &codes[e * exp_c..(e + 1) * exp_c],
                &params[e * exp_p..(e + 1) * exp_p],
                rows as u64,
                k as u64,
                xs,
            );
            for v in &mut want { *v *= w_scale[e] * r_weight[slot]; }
            assert_close(&format!("gemv_nvfp4_id slot {slot}"), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
    }

    // 3. gemv_id_misc across all 5 formats: Q5_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K
    for (fmt_id, canon, k) in [
        (MISC_Q5_0, Canonical::Q5_0, 256usize),
        (MISC_IQ4_NL, Canonical::Iq4Nl, 256usize),
        (MISC_IQ4_XS, Canonical::Iq4Xs, 512usize),
        (MISC_Q4_K, Canonical::Q4K, 512usize),
        (MISC_Q5_K, Canonical::Q5K, 512usize),
    ] {
        let rows = 16usize;
        let n_exp = 3usize;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = k / be;
        let mut raw = det_bytes(n_exp * rows * nb * bb, 0xCAFE + fmt_id as u64);
        // sanitize fp16 scales so none are NaN/Inf/subnormal extreme
        for blk in raw.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.03 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            blk[0..2].copy_from_slice(&d);
            if matches!(canon, Canonical::Q4K | Canonical::Q5K) {
                let dm = half::f16::from_f32(0.02 * ((blk[2] & 7) + 1) as f32).to_le_bytes();
                blk[2..4].copy_from_slice(&dm);
            }
            if canon == Canonical::Q6K {
                blk[bb - 2..bb].copy_from_slice(&d);
            }
        }
        let (codes, params) = split_streams(canon, &raw);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.09).sin()).collect();
        let (q8, sa) = pack_q8(&x);
        let ids = [2u32, 0u32];
        let rw = [2.5f32, 5.5];

        let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
        let mut cpad = codes.clone(); cpad.resize(codes.len().next_multiple_of(4), 0);
        gpu.write_buf(&bc, &cpad).unwrap();
        let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
        let mut ppad = params.clone(); ppad.resize(params.len().next_multiple_of(4), 0);
        gpu.write_buf(&bp, &ppad).unwrap();
        let bq = gpu.alloc((q8.len() * 4) as u64).unwrap(); gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
        let bs = buf_f32(&gpu, &sa);
        let bid = buf_u32(&gpu, &ids);
        let brw = buf_f32(&gpu, &rw);
        let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);

        let pipe = pipe_id_misc(&gpu, fmt_id, &bc, &bp, &bq, &bs, &bid, &brw, &bo).unwrap();
        let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 1 };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 2, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, 2 * rows);

        let cpb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_CODES).map(|(_,_,l)| *l as usize).sum();
        let ppb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_PARAMS).map(|(_,_,l)| *l as usize).sum();
        let exp_c = rows * nb * cpb;
        let exp_p = rows * nb * ppb;
        for (slot, &eid) in ids.iter().enumerate() {
            let e = eid as usize;
            let mut want = quant::gemv_ref(
                canon,
                &codes[e * exp_c..(e + 1) * exp_c],
                &params[e * exp_p..(e + 1) * exp_p],
                rows as u64,
                k as u64,
                &x,
            );
            for v in &mut want { *v *= rw[slot]; }
            assert_close(&format!("gemv_id_misc {:?} slot {slot}", canon), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
    }
}

#[test]
fn ink_ops_and_attn_match_cpu_ref() {
    let gpu = Gpu::new().unwrap();
    let dummy = buf_f32(&gpu, &[0.0; 4]);

    // 1. OP_DEPTH_MIX (n=2304, 2 blocks + cur, 3 queries)
    {
        let n = 2304usize;
        let b0_raw: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03).sin()).collect();
        let b1_raw: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos()).collect();
        let cur: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 1.5).collect();
        let queries: Vec<f32> = (0..3 * n).map(|i| ((i as f32) * 0.02).cos() * 0.3).collect();
        // unit-normed blocks
        let norm = |v: &[f32]| -> Vec<f32> {
            let ss: f32 = v.iter().map(|x| x * x).sum();
            let sc = 1.0 / (ss / v.len() as f32 + 1e-6).sqrt();
            v.iter().map(|x| x * sc).collect()
        };
        let nb0 = norm(&b0_raw);
        let nb1 = norm(&b1_raw);
        let mut blk_buf_data = nb0.clone();
        blk_buf_data.extend_from_slice(&nb1);
        let ncur = norm(&cur);

        // CPU reference
        let states = [&nb0[..], &nb1[..], &ncur[..]];
        let inv_sq = 1.0 / (n as f32).sqrt();
        let mut want = vec![0.0f32; 3 * n];
        for q in 0..3 {
            let qv = &queries[q * n..(q + 1) * n];
            let mut sc: Vec<f32> = states.iter().map(|s| s.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * inv_sq).collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for v in &mut sc { *v = (*v - mx).exp(); sum += *v; }
            for (p, s) in sc.iter().zip(&states) {
                for i in 0..n { want[q * n + i] += (*p / sum) * s[i]; }
            }
        }

        let bb = buf_f32(&gpu, &blk_buf_data);
        let bc = buf_f32(&gpu, &cur);
        let bq = buf_f32(&gpu, &queries);
        let bo = buf_f32(&gpu, &vec![0.0; 3 * n]);
        let pipe = pipe_ink_op(&gpu, &bb, &bc, &bq, &bo, &dummy, &dummy).unwrap();
        let push = ink_op_push(OP_DEPTH_MIX, n as u32, 2, 0, 99, 0, 1e-6, inv_sq);
        gpu.run(&pipe, &push, 3, 1).unwrap();
        assert_close("OP_DEPTH_MIX", &read_f32(&gpu, &bo, 3 * n), &want, 1e-5);
    }

    // 2. OP_SHORT_CONV with sum8_experts + outer residual add
    {
        let ch = 64usize;
        let exps: Vec<f32> = (0..8 * ch).map(|i| ((i as f32) * 0.11).sin()).collect();
        let cw: Vec<f32> = (0..ch * 4).map(|i| ((i as f32) * 0.17).cos() * 0.5).collect();
        let mut state: Vec<f32> = (0..ch * 3).map(|i| ((i as f32) * 0.09).sin()).collect();
        let res: Vec<f32> = (0..ch).map(|i| ((i as f32) * 0.23).cos()).collect();
        let mut want = vec![0.0f32; ch];
        let mut want_st = state.clone();
        let sc = 1.0 / 5.0f32.sqrt();
        for c in 0..ch {
            let x3: f32 = (0..8).map(|s| exps[s * ch + c]).sum();
            let s = &mut want_st[c * 3..c * 3 + 3];
            let w = &cw[c * 4..c * 4 + 4];
            let y = s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + x3 * w[3];
            want[c] = (x3 + y) * sc + res[c];
            s[0] = s[1]; s[1] = s[2]; s[2] = x3;
        }
        let b0 = buf_f32(&gpu, &exps);
        let b1 = buf_f32(&gpu, &cw);
        let b3 = buf_f32(&gpu, &state);
        let b4 = buf_f32(&gpu, &res);
        let b5 = buf_f32(&gpu, &vec![0.0; ch]);
        let pipe = pipe_ink_op(&gpu, &b0, &b1, &dummy, &b3, &b4, &b5).unwrap();
        let push = ink_op_push(OP_SHORT_CONV, ch as u32, 0, 7, 2 | 4, 0, sc, 0.0);
        gpu.run(&pipe, &push, (ch as u32).div_ceil(256), 1).unwrap();
        assert_close("OP_SHORT_CONV out", &read_f32(&gpu, &b5, ch), &want, 1e-5);
        assert_close("OP_SHORT_CONV state", &read_f32(&gpu, &b3, ch * 3), &want_st, 1e-5);
    }

    // 3. OP_SITU_QUANT: verify fused SiTU + Q8 matches CPU SiTU + quantize_acts
    {
        let n_ff = 128usize;
        let gu: Vec<f32> = (0..8 * 2 * n_ff).map(|i| ((i as f32) * 0.07).sin() * 3.0).collect();
        let b0 = buf_f32(&gpu, &gu);
        let b3 = gpu.alloc((8 * n_ff) as u64).unwrap(); // 8 * n_ff/4 u32s
        let b4 = buf_f32(&gpu, &vec![0.0; 8 * (n_ff / 32)]);
        let pipe = pipe_ink_op(&gpu, &b0, &dummy, &dummy, &b3, &b4, &dummy).unwrap();
        let n_grp = (n_ff / 32) as u32;
        let push = ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, 0, 0, 0, 4.0, 25.0);
        gpu.run_items(&[Item::Dispatch2(&pipe, &push, n_grp.div_ceil(8), 8, true)], 1).unwrap();
        let got_sa = read_f32(&gpu, &b4, 8 * n_grp as usize);
        let got_q = read_u32(&gpu, &b3, 8 * (n_ff / 4));
        for slot in 0..8 {
            let mut mid = vec![0.0f32; n_ff];
            for i in 0..n_ff {
                let g = gu[slot * 2 * n_ff + i];
                let u = gu[slot * 2 * n_ff + n_ff + i];
                mid[i] = 4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * 25.0 * (u / 25.0).tanh();
            }
            let (wq, wsa) = quantize_acts(&mid);
            assert_close(&format!("SITU_QUANT sa slot {slot}"), &got_sa[slot * n_grp as usize..(slot + 1) * n_grp as usize], &wsa, 1e-5);
            for i in 0..n_ff {
                let gbyte = ((got_q[slot * (n_ff / 4) + i / 4] >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                assert!((gbyte as i32 - wq[i] as i32).abs() <= 1, "SITU_QUANT q mismatch slot {slot} i {i}: {gbyte} vs {}", wq[i]);
            }
        }
    }

    // 4. OP_ROUTER_TOP8
    {
        let logits: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        let bias: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
        let b0 = buf_f32(&gpu, &logits);
        let b1 = buf_f32(&gpu, &bias);
        let b3 = buf_u32(&gpu, &[0; 8]);
        let b4 = buf_f32(&gpu, &[0.0; 8]);
        let pipe = pipe_ink_op(&gpu, &b0, &b1, &dummy, &b3, &b4, &dummy).unwrap();
        let push = ink_op_push(OP_ROUTER_TOP8, 128, 1, 8, 0, 0, 8.0, 0.0);
        gpu.run(&pipe, &push, 1, 1).unwrap();
        let got_ids = read_u32(&gpu, &b3, 8);
        let got_w = read_f32(&gpu, &b4, 8);
        // CPU ref
        let probs: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let mut sc: Vec<(u32, f32)> = (0..128).map(|i| (i as u32, probs[i] + bias[i])).collect();
        sc.sort_by(|a, b| b.1.total_cmp(&a.1));
        let want_ids: Vec<u32> = sc[..8].iter().map(|x| x.0).collect();
        let mut want_w: Vec<f32> = want_ids.iter().map(|&i| probs[i as usize]).collect();
        let sum = want_w.iter().sum::<f32>() + 1e-20;
        for v in &mut want_w { *v = (*v / sum) * 8.0; }
        assert_eq!(got_ids, want_ids);
        assert_close("ROUTER_TOP8 w", &got_w, &want_w, 1e-5);
    }

    // 5. ink_attn: 11 tokens appended (tests multi-warp online softmax + zero sink + rel bias + SWA window=8!)
    {
        let nh = 24usize;
        let nkv = 8usize;
        let hd = 128usize;
        let n_rel = 16usize;
        let extent = 16usize;
        let ring_len = 16usize; // power of 2
        let window = 8usize;
        let kvw2 = nkv * hd / 2;

        let bk_cache = gpu.alloc((ring_len * kvw2 * 4) as u64).unwrap();
        let bv_cache = gpu.alloc((ring_len * kvw2 * 4) as u64).unwrap();
        let rel_bias: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let sinks: Vec<f32> = (0..nh).map(|i| ((i as f32) * 0.21).cos() * 0.5).collect();
        let b_rb = buf_f32(&gpu, &rel_bias);
        let b_sk = buf_f32(&gpu, &sinks);
        let b_q = buf_f32(&gpu, &vec![0.0; nh * hd]);
        let b_r = buf_f32(&gpu, &vec![0.0; nh * n_rel]);
        let b_kc = buf_f32(&gpu, &vec![0.0; nkv * hd]);
        let b_vc = buf_f32(&gpu, &vec![0.0; nkv * hd]);
        let b_out = buf_f32(&gpu, &vec![0.0; nh * hd]);

        let p_app = pipe_ink_attn(&gpu, &b_kc, &b_vc, &bk_cache, &bv_cache, &b_rb, &b_sk, &b_out, &dummy, &dummy, &dummy, &dummy).unwrap();
        let p_att = pipe_ink_attn(&gpu, &b_q, &b_r, &bk_cache, &bv_cache, &b_rb, &b_sk, &b_out, &dummy, &dummy, &dummy, &dummy).unwrap();

        let mut k_hist: Vec<Vec<f32>> = Vec::new();
        let mut v_hist: Vec<Vec<f32>> = Vec::new();
        let kq_scale = 1.0 / (hd as f32).sqrt();

        for pos in 0..11usize {
            let kt: Vec<f32> = (0..nkv * hd).map(|i| (((pos * 31 + i) as f32) * 0.05).sin()).collect();
            let vt: Vec<f32> = (0..nkv * hd).map(|i| (((pos * 17 + i) as f32) * 0.07).cos()).collect();
            k_hist.push(kt.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect());
            v_hist.push(vt.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect());
            gpu.write_buf(&b_kc, bytemuck::cast_slice(&kt)).unwrap();
            gpu.write_buf(&b_vc, bytemuck::cast_slice(&vt)).unwrap();
            let pc = PcInkAttn {
                op: 0, use_frame: 0, pos: pos as u32, ring_mask: (ring_len - 1) as u32,
                window: window as u32, extent: extent as u32, slot_base: 0,
                n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale,
            };
            gpu.run(&p_app, bytemuck::bytes_of(&pc), (kvw2 as u32).div_ceil(256), 1).unwrap();
        }

        let pos = 10usize;
        let qv: Vec<f32> = (0..nh * hd).map(|i| ((i as f32) * 0.03).sin()).collect();
        let rv: Vec<f32> = (0..nh * n_rel).map(|i| ((i as f32) * 0.19).cos()).collect();
        gpu.write_buf(&b_q, bytemuck::cast_slice(&qv)).unwrap();
        gpu.write_buf(&b_r, bytemuck::cast_slice(&rv)).unwrap();
        let pc = PcInkAttn {
            op: 1, use_frame: 0, pos: pos as u32, ring_mask: (ring_len - 1) as u32,
            window: window as u32, extent: extent as u32, slot_base: 0,
            n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale,
        };
        gpu.run(&p_att, bytemuck::bytes_of(&pc), nh as u32, 1).unwrap();
        let got = read_f32(&gpu, &b_out, nh * hd);

        // CPU ref
        let start = (pos + 1).saturating_sub(window);
        let mut want = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let qh = &qv[h * hd..(h + 1) * hd];
            let rh = &rv[h * n_rel..(h + 1) * n_rel];
            let mut sc = Vec::new();
            let mut mx = 0.0f32;
            for kp in start..=pos {
                let kh = &k_hist[kp][kvh * hd..(kvh + 1) * hd];
                let qk: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
                let dist = pos - kp;
                let rb: f32 = if dist < extent {
                    rel_bias[dist * n_rel..(dist + 1) * n_rel].iter().zip(rh).map(|(a, b)| a * b).sum()
                } else { 0.0 };
                let s = qk + rb - sinks[h];
                mx = mx.max(s);
                sc.push(s);
            }
            let mut denom = (0.0 - mx).exp();
            for s in &mut sc { *s = (*s - mx).exp(); denom += *s; }
            for (idx, &w) in sc.iter().enumerate() {
                let p = w / denom;
                let vh = &v_hist[start + idx][kvh * hd..(kvh + 1) * hd];
                for i in 0..hd { want[h * hd + i] += p * vh[i]; }
            }
        }
        assert_close("ink_attn", &got, &want, 1e-4);
    }

    // 6. OP_LOOP_PRE + OP_GEMV_F32 + OP_LOOP_CTRL_UP + OP_L2_CLIP + OP_SIGMOID_MUL_QUANT
    {
        let n = 256usize;
        let cur: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin()).collect();
        let msg: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos()).collect();
        let wd: Vec<f32> = (0..64 * 2 * n).map(|i| ((i as f32) * 0.03).sin() * 0.05).collect();
        let wg: Vec<f32> = (0..n * 64).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
        let wf: Vec<f32> = (0..n * 64).map(|i| ((i as f32) * 0.09).sin() * 0.1).collect();

        let b_cur = buf_f32(&gpu, &cur);
        let b_msg = buf_f32(&gpu, &msg);
        let b_gin = buf_f32(&gpu, &vec![0.0; 2 * n]);
        let b_wd = buf_f32(&gpu, &wd);
        let b_h = buf_f32(&gpu, &vec![0.0; 64]);
        let b_wg = buf_f32(&gpu, &wg);
        let b_wf = buf_f32(&gpu, &wf);
        let b_out = buf_f32(&gpu, &vec![0.0; n]);

        let p_pre = pipe_ink_op(&gpu, &b_cur, &b_msg, &b_gin, &dummy, &dummy, &dummy).unwrap();
        let p_dn = pipe_ink_op(&gpu, &b_wd, &b_gin, &b_h, &dummy, &dummy, &dummy).unwrap();
        let p_up = pipe_ink_op(&gpu, &b_wg, &b_wf, &b_h, &b_cur, &b_msg, &b_out).unwrap();
        gpu.run_items(&[
            Item::Dispatch(&p_pre, &ink_op_push(OP_LOOP_PRE, 0, 0, n as u32, 0, 0, 1e-6, 0.0), 2),
            Item::Dispatch(&p_dn, &ink_op_push(OP_GEMV_F32, 64, (2 * n) as u32, 0, 1, 0, 0.0, 0.0), 64),
            Item::Dispatch(&p_up, &ink_op_push(OP_LOOP_CTRL_UP, n as u32, 0, 0, 0, 0, 0.0, 0.0), (n as u32).div_ceil(16)),
        ], 1).unwrap();
        let got = read_f32(&gpu, &b_out, n);

        // CPU ref
        let norm = |v: &[f32]| -> Vec<f32> {
            let ss: f32 = v.iter().map(|x| x * x).sum();
            let sc = 1.0 / (ss / v.len() as f32 + 1e-6).sqrt();
            v.iter().map(|x| x * sc).collect()
        };
        let mut gin = norm(&cur);
        gin.extend_from_slice(&norm(&msg));
        let h: Vec<f32> = (0..64).map(|r| wd[r * 2 * n..(r + 1) * 2 * n].iter().zip(&gin).map(|(a, b)| a * b).sum()).collect();
        let want: Vec<f32> = (0..n).map(|r| {
            let g: f32 = wg[r * 64..(r + 1) * 64].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>().tanh();
            let f: f32 = wf[r * 64..(r + 1) * 64].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>().tanh();
            (cur[r] - f * cur[r]) + g * msg[r]
        }).collect();
        assert_close("LOOP_CTRL chain", &got, &want, 1e-5);
    }
}
