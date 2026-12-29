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

fn try_vk_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but vk::Gpu::new() failed: {e}");
            }
            eprintln!("skipping Vulkan kernel test: {e}");
            None
        }
    }
}

#[test]
#[cfg(target_os = "linux")]
fn wave32_q8_gate_matches_f32_input_oracle() {
    let Some(gpu) = try_vk_gpu() else { return };
    if !kernels::qwen4::use_qsa_wave32(&gpu) { return; }
    // Cross both tile boundaries, exercise signed codes and both packed scales.
    let (rows, k, tokens) = (73usize, 96usize, 67usize);
    let codes = det_bytes(rows * k, 42);
    let scales: Vec<_> = (0..rows * k / 32).map(|i| half::f16::from_f32((i % 7 + 1) as f32 / 512.0)).collect();
    let x: Vec<_> = (0..tokens * k).map(|i| (i as f32 * 0.127).sin()).collect();
    let mut want = Vec::new();
    for input in x.chunks_exact(k) {
        for row in 0..rows {
            want.push(input.iter().enumerate().map(|(j, &v)| {
                let i = row * k + j;
                v * codes[i] as i8 as f32 * scales[i / 32].to_f32()
            }).sum::<f32>());
        }
    }
    let c = buf_u32(&gpu, bytemuck::cast_slice(&codes));
    let mut bits: Vec<_> = scales.iter().map(|s| s.to_bits()).collect();
    bits.push(0);
    let s = buf_u32(&gpu, bytemuck::cast_slice(&bits));
    let a = buf_f32(&gpu, &x);
    let d = buf_u32(&gpu, &[0]);
    for m in [1, 4, 0] {
        let n = if m == 0 { tokens } else { m as usize };
        let out = buf_f32(&gpu, &vec![f32::NAN; rows * n]);
        let pipe = pipe_ink_op_m(&gpu, OP_GATE_Q8_F32, m, &c, &a, &out, &s, &d, &d).unwrap();
        let (gx, gy, count) = if m == 0 { (rows.div_ceil(64), n.div_ceil(64), n * 2) } else { (rows.div_ceil(8), 1, 0) };
        let push = ink_op_push(OP_GATE_Q8_F32, rows as u32, k as u32, 0, count as u32, k as u32, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&pipe, &push, gx as u32, gy as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &out, rows * n);
        assert!(got.iter().all(|v| v.is_finite()));
        assert_close("Q8 gate", &got, &want[..rows * n], 1e-5);
    }
}

#[test]
#[cfg(target_os = "linux")]
fn iq_contiguous_verify_matches_two_decode_steps() {
    let Some(gpu) = try_vk_gpu() else { return };
    if gpu.coopmat.f16_m != 8 { return; }
    let tables = buf_u32(&gpu, &kernels::tables_u32());
    for (canon, k) in [
        (Canonical::Iq4Xs, 5120usize), (Canonical::Iq4Xs, 6144), (Canonical::Iq4Xs, 17408),
        (Canonical::Iq3S, 5120), (Canonical::Iq3Xxs, 17408),
    ] {
        let rows = 19usize;
        let bytes = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * (k / 256) * bytes, 23);
        for block in raw.chunks_exact_mut(bytes) {
            block[..2].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
        }
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_u32(&gpu, bytemuck::cast_slice(&codes));
        let bp = buf_u32(&gpu, bytemuck::cast_slice(&params));
        let x: Vec<_> = (0..2 * k).map(|i| (i as f32 * 0.017).sin()).collect();
        let (q, s) = pack_q8(&x);
        let pc = kernels::PcL4t { n_rows: rows as u32, n_blocks: (k / 256) as u32 };
        let run = |start: usize, count: usize| {
            let end = start + count;
            let bq = buf_u32(&gpu, bytemuck::cast_slice(&q[start * k / 4..end * k / 4]));
            let bs = buf_f32(&gpu, &s[start * k / 32..end * k / 32]);
            let out = buf_f32(&gpu, &vec![0.0; rows * count]);
            let pipe = if canon == Canonical::Iq4Xs {
                let spec: &[(u32, u32)] = if count == 2 { &[(0, 2), (1, 0), (2, 1)] } else { &[] };
                gpu.new_pipe(kernels::L4T_SPV, &[&bc, &bp, &bq, &bs, &out], 8, 256, spec)
            } else {
                let (fmt, cb, pb) = if canon == Canonical::Iq3S { (19, 64, 46) } else { (18, 96, 2) };
                let spec = [(0, fmt), (1, cb), (2, pb), (3, 2), (4, 1)];
                let spec = if count == 2 { &spec[..] } else { &spec[..3] };
                gpu.new_pipe(kernels::IQ3_SPV, &[&bc, &bp, &bq, &bs, &out, &tables], 8, 256, spec)
            }.unwrap();
            gpu.run(&pipe, bytemuck::bytes_of(&pc), pc.n_rows.div_ceil(8), 1).unwrap();
            read_f32(&gpu, &out, rows * count)
        };
        assert_eq!(run(0, 2), [run(0, 1), run(1, 1)].concat(), "{canon:?} K={k}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn flint_dense_pair_matches_scalar() {
    let Some(gpu) = try_vk_gpu() else { return };
    if !gpu.coopmat.supported || gpu.coopmat.f16_m != 8 { return; }
    let rows = 32;
    let zero = buf_u32(&gpu, &[0]);
    let ws = buf_f32(&gpu, &[0.00371]);
    for k in [1024usize, 2048, 4096, 6144] {
        let codes = buf_u32(&gpu, bytemuck::cast_slice(&det_bytes(rows * k / 2, 17)));
        let params = buf_u32(&gpu, &vec![0x37313234; rows * k / 64]);
        let acts = det_bytes(k * 4, 51);
        let scales: Vec<_> = (0..k / 8).map(|i| 0.0013 * (i + 1) as f32).collect();
        let run = |start: usize, m: usize| {
            let a = buf_u32(&gpu, bytemuck::cast_slice(&acts[start*k..(start+m)*k]));
            let s = buf_f32(&gpu, &scales[start*k/32..(start+m)*k/32]);
            let out = buf_f32(&gpu, &vec![f32::NAN; rows * m]);
            let pipe = gpu.new_pipe_sg(GEMV_NVFP4_ID_SPV, &[&codes,&params,&a,&s,&zero,&ws,&ws,&out],
                20, 256, &[(0, 1), (1, (k <= 2048) as u32), (2, 0), (3, (m - 1) as u32)], 32).unwrap();
            let pc = PcNvfp4Id { n_rows: rows as u32, n_blocks64: (k/64) as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
            gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 4, 1, true)], 1).unwrap();
            read_f32(&gpu, &out, rows*m)
        };
        assert_eq!(run(0, 2), [run(0, 1), run(1, 1)].concat(), "K={k}");
        assert_eq!(run(0, 4), [run(0, 1), run(1, 1), run(2, 1), run(3, 1)].concat(), "K={k}");
    }
}

#[test]
fn gemv_q8_and_nvfp4_id_and_misc_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };

    // Scalar tail, full unrolled tiles, and a partial tile with odd scale stride.
    for k in [256usize, 2048, 4096 + 32] {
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

        // Two-row verification reads distinct activation and scale strides.
        let x1: Vec<_> = x.iter().rev().map(|v| v * 0.37).collect();
        let (q1, s1) = pack_q8(&x1);
        let q = [q8, q1].concat();
        let bq = gpu.alloc((q.len() * 4) as u64).unwrap();
        gpu.write_buf(&bq, bytemuck::cast_slice(&q)).unwrap();
        let bs = buf_f32(&gpu, &[sa, s1].concat());
        let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);
        let pipe = pipe_q8_m(&gpu, 2, &bc, &bp, &bq, &bs, &bo).unwrap();
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1).unwrap();
        let got = read_f32(&gpu, &bo, 2 * rows);
        let want1 = quant::gemv_ref(Canonical::Q8, &codes, &params, rows as u64, k as u64, &x1);
        assert!(got.iter().all(|v| v.is_finite()));
        assert_close("gemv_q8 M=2", &got, &[want, want1].concat(), 1e-5);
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
        let pc = PcNvfp4Id {
            n_rows: rows as u32,
            n_blocks64: nb64 as u32,
            act_stride_u32: (k / 4) as u32,
            sa_stride: (k / 32) as u32,
            apply_rw: 1,
        };
        let mut expected = Vec::with_capacity(2 * rows);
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
            expected.extend(want);
        }
        for (swar, two_rows) in [(false, false), (false, true), (true, false), (true, true)] {
            let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);
            let pipe = pipe_nvfp4_id_m_opt(
                &gpu, 1, swar, two_rows, &bc, &bp, &bq, &bs, &bid, &bws, &brw, &bo,
            ).unwrap();
            let gx = (rows as u32).div_ceil(if two_rows { 16 } else { 8 });
            gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), gx, 2, true)], 1).unwrap();
            let got = read_f32(&gpu, &bo, 2 * rows);
            for (slot, (actual, want)) in got.chunks_exact(rows).zip(expected.chunks_exact(rows)).enumerate() {
                assert_close(&format!("nvfp4 slot={slot} swar={swar} two_rows={two_rows}"), actual, want, 1e-4);
            }
        }
    }

    // 3. gemv_id_misc across all 7 formats: Q5_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q8_0, Q6_K
    for (fmt_id, canon, k) in [
        (MISC_Q5_0, Canonical::Q5_0, 256usize),
        (MISC_IQ4_NL, Canonical::Iq4Nl, 256usize),
        (MISC_IQ4_XS, Canonical::Iq4Xs, 512usize),
        (MISC_Q4_K, Canonical::Q4K, 512usize),
        (MISC_Q5_K, Canonical::Q5K, 512usize),
        (MISC_Q8_0, Canonical::Q8, 256usize),
        (MISC_Q6_K, Canonical::Q6K, 512usize),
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
    let Some(gpu) = try_vk_gpu() else { return };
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

#[test]
fn batched_m4_kernels_and_moe_dedup_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let dummy = buf_f32(&gpu, &[0.0; 16]);
    let buf_bytes = |gpu: &Gpu, data: &[u8]| -> Buf {
        let b = gpu.alloc((data.len().max(4) as u64).next_multiple_of(4)).unwrap();
        if !data.is_empty() { gpu.write_buf(&b, data).unwrap(); }
        b
    };
    let quant_q8 = |x: &[f32]| -> (Vec<i32>, Vec<f32>, Vec<f32>) {
        let (q, sa) = quantize_acts(x);
        let mut words = vec![0u32; x.len() / 4];
        let mut xq = vec![0.0f32; x.len()];
        for (i, &v) in q.iter().enumerate() {
            words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
            xq[i] = v as f32 * sa[i / 32];
        }
        (words.into_iter().map(|w| w as i32).collect(), sa, xq)
    };

    // 1. gemv_q8_m at M=3 and M=4 (probing ANV no-spill) vs sequential gemv_ref
    for m_batch in [3usize, 4usize] {
        let rows = 32usize;
        let k = 512usize;
        let nb = k / 32;
        let raw = det_bytes(rows * nb * 34, 0x100 + m_batch as u64);
        let mut codes = Vec::with_capacity(rows * nb * 32);
        let mut params = Vec::with_capacity(rows * nb * 2);
        for blk in raw.chunks_exact(34) {
            let d = half::f16::from_f32(0.02 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            params.extend_from_slice(&d);
            codes.extend_from_slice(&blk[2..34]);
        }
        let mut q8_all = Vec::new();
        let mut sa_all = Vec::new();
        let mut want_all = Vec::new();
        for m in 0..m_batch {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 17) as f32) * 0.03).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_all.extend_from_slice(&q8);
            sa_all.extend_from_slice(&sa);
            want_all.extend_from_slice(&quant::gemv_ref(Canonical::Q8, &codes, &params, rows as u64, k as u64, &xq));
        }
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_all));
        let bs = buf_f32(&gpu, &sa_all);
        let bo = buf_f32(&gpu, &vec![0.0; m_batch * rows]);
        let pipe = pipe_q8_m(&gpu, m_batch as u32, &bc, &bp, &ba, &bs, &bo).unwrap();
        let pc = PcQ8 { n_rows: rows as u32, n_blocks: nb as u32, mode: 0 };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1).unwrap();
        assert_close(&format!("gemv_q8 M={m_batch}"), &read_f32(&gpu, &bo, m_batch * rows), &want_all, 1e-4);
    }

    // 2. OP_ROUTER_DEDUP + gemv_nvfp4_id_m (M=4) with forced 2x/3x/4x shared experts + all-unique
    {
        let m_batch = 4usize;
        let k_exp = 8usize;
        let n_exp = 16usize;
        let rows = 32usize;
        let k = 256usize;
        let nb64 = k / 64;
        let mut codes = det_bytes(n_exp * rows * nb64 * 32, 0xBEEF);
        let mut params = vec![0u8; n_exp * rows * nb64 * 4];
        for (i, b) in params.iter_mut().enumerate() {
            *b = 0x30 + (i as u8 & 7);
        }
        let w_scale: Vec<f32> = (0..n_exp).map(|e| 0.5 + 0.05 * e as f32).collect();
        // Forced overlaps: expert 0 hit by all 4 tokens, expert 3 hit by 3 tokens, expert 7 by 2 tokens, rest unique
        let ids: Vec<u32> = vec![
            0, 1, 2, 3, 4, 5, 6, 7,
            0, 3, 7, 8, 9, 10, 11, 12,
            0, 3, 13, 14, 15, 1, 2, 4,
            0, 5, 6, 8, 9, 10, 11, 12,
        ];
        let rw: Vec<f32> = (0..m_batch * k_exp).map(|i| 0.5 + 0.1 * (i % 7) as f32).collect();
        let mut q8_tok = Vec::new();
        let mut sa_tok = Vec::new();
        let mut xq_tok = Vec::new();
        for m in 0..m_batch {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 31) as f32) * 0.04).cos()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_tok.extend_from_slice(&q8);
            sa_tok.extend_from_slice(&sa);
            xq_tok.push(xq);
        }
        let b_ids = buf_bytes(&gpu, bytemuck::cast_slice(&ids));
        let b_dedup = buf_bytes(&gpu, &vec![0u8; (1 + m_batch * k_exp * (2 + m_batch)) * 4]);
        let p_dedup = pipe_ink_op_m(&gpu, OP_ROUTER_DEDUP, m_batch as u32, &b_ids, &b_dedup, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run(&p_dedup, &ink_op_push(OP_ROUTER_DEDUP, (m_batch * k_exp) as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1).unwrap();

        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_tok));
        let bs = buf_f32(&gpu, &sa_tok);
        let bws = buf_f32(&gpu, &w_scale);
        let brw = buf_f32(&gpu, &rw);
        let bo = buf_f32(&gpu, &vec![0.0; m_batch * k_exp * rows]);
        // gate_up mode (apply_rw=0, shared activation per token: tok = slot >> 3)
        let p_gu = pipe_nvfp4_id_m(&gpu, m_batch as u32, &bc, &bp, &ba, &bs, &b_dedup, &bws, &brw, &bo).unwrap();
        let pc = PcNvfp4Id {
            n_rows: rows as u32,
            n_blocks64: nb64 as u32,
            act_stride_u32: (k / 4) as u32,
            sa_stride: (k / 32) as u32,
            apply_rw: 0,
        };
        gpu.run_items(&[Item::Dispatch2(&p_gu, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), (m_batch * k_exp) as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, m_batch * k_exp * rows);

        let exp_c = rows * nb64 * 32;
        let exp_p = rows * nb64 * 4;
        for slot in 0..m_batch * k_exp {
            let eid = ids[slot] as usize;
            let tok = slot / k_exp;
            let mut want = quant::gemv_ref(Canonical::Nvfp4, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_tok[tok]);
            for v in &mut want { *v *= w_scale[eid]; }
            assert_close(&format!("nvfp4_dedup gu slot {slot}"), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }

        // Also test down mode (apply_rw=1, per-slot activations)
        let mut q8_sl = Vec::new();
        let mut sa_sl = Vec::new();
        let mut xq_sl = Vec::new();
        for slot in 0..m_batch * k_exp {
            let x: Vec<f32> = (0..k).map(|i| (((i + slot * 13) as f32) * 0.05).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_sl.extend_from_slice(&q8);
            sa_sl.extend_from_slice(&sa);
            xq_sl.push(xq);
        }
        let ba2 = buf_bytes(&gpu, bytemuck::cast_slice(&q8_sl));
        let bs2 = buf_f32(&gpu, &sa_sl);
        let p_dn = pipe_nvfp4_id_m(&gpu, m_batch as u32, &bc, &bp, &ba2, &bs2, &b_dedup, &bws, &brw, &bo).unwrap();
        let pc_dn = PcNvfp4Id { n_rows: rows as u32, n_blocks64: nb64 as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 1 };
        gpu.run_items(&[Item::Dispatch2(&p_dn, bytemuck::bytes_of(&pc_dn), (rows as u32).div_ceil(8), (m_batch * k_exp) as u32, true)], 1).unwrap();
        let got_dn = read_f32(&gpu, &bo, m_batch * k_exp * rows);
        for slot in 0..m_batch * k_exp {
            let eid = ids[slot] as usize;
            let mut want = quant::gemv_ref(Canonical::Nvfp4, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_sl[slot]);
            for v in &mut want { *v *= w_scale[eid] * rw[slot]; }
            assert_close(&format!("nvfp4_dedup dn slot {slot}"), &got_dn[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
        // Compare every routed slot, including the second half of the batched grid.
        #[cfg(target_os = "linux")]
        if gpu.coopmat.f16_m == 8 {
            let slots = (m_batch * k_exp) as u32;
            let decode = pipe_nvfp4_id_m_opt(&gpu, 1, false, true, &bc, &bp, &ba2, &bs2, &b_ids, &bws, &brw, &bo).unwrap();
            let verify = pipe_nvfp4_id_m_opt(&gpu, m_batch as u32, false, true, &bc, &bp, &ba2, &bs2, &b_dedup, &bws, &brw, &bo).unwrap();
            let run = |pipe: &vk::Pipe, width| {
                gpu.run_items(&[Item::Dispatch2(pipe, bytemuck::bytes_of(&pc_dn), (rows as u32).div_ceil(width), slots, true)], 1).unwrap();
                read_f32(&gpu, &bo, slots as usize * rows)
            };
            let expected = run(&decode, 16);
            gpu.write_buf(&bo, bytemuck::cast_slice(&vec![f32::NAN; expected.len()])).unwrap();
            assert_eq!(run(&verify, 8), expected);
        }
        codes.clear();
    }

    // 2b. OP_ROUTER_DEDUP + gemv_id_misc_m (M=4) across all 7 non-NVFP4 formats (gu + dn)
    for (fmt_id, canon, k) in [
        (MISC_Q5_0, Canonical::Q5_0, 256usize),
        (MISC_IQ4_NL, Canonical::Iq4Nl, 256usize),
        (MISC_IQ4_XS, Canonical::Iq4Xs, 512usize),
        (MISC_Q4_K, Canonical::Q4K, 512usize),
        (MISC_Q5_K, Canonical::Q5K, 512usize),
        (MISC_Q8_0, Canonical::Q8, 256usize),
        (MISC_Q6_K, Canonical::Q6K, 512usize),
        (MISC_Q2_K, Canonical::Q2K, 512usize),
    ] {
        let m_batch = 4usize;
        let k_exp = 8usize;
        let n_exp = 16usize;
        let rows = 16usize;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = k / be;
        let mut raw = det_bytes(n_exp * rows * nb * bb, 0x7777 + fmt_id as u64);
        for blk in raw.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.03 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            let dm = half::f16::from_f32(0.02 * ((blk[2] & 7) + 1) as f32).to_le_bytes();
            if canon == Canonical::Q6K {
                blk[bb - 2..bb].copy_from_slice(&d);
            } else if canon == Canonical::Q2K {
                blk[80..82].copy_from_slice(&d);
                blk[82..84].copy_from_slice(&dm);
            } else {
                blk[0..2].copy_from_slice(&d);
                if matches!(canon, Canonical::Q4K | Canonical::Q5K) {
                    blk[2..4].copy_from_slice(&dm);
                }
            }
        }
        let (codes, params) = split_streams(canon, &raw);
        let ids: Vec<u32> = vec![
            0, 1, 2, 3, 4, 5, 6, 7,
            0, 3, 7, 8, 9, 10, 11, 12,
            0, 3, 13, 14, 15, 1, 2, 4,
            0, 5, 6, 8, 9, 10, 11, 12,
        ];
        let rw: Vec<f32> = (0..m_batch * k_exp).map(|i| 0.5 + 0.1 * (i % 7) as f32).collect();
        let mut q8_tok = Vec::new();
        let mut sa_tok = Vec::new();
        let mut xq_tok = Vec::new();
        for m in 0..m_batch {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 19) as f32) * 0.04).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_tok.extend_from_slice(&q8);
            sa_tok.extend_from_slice(&sa);
            xq_tok.push(xq);
        }
        let b_ids = buf_bytes(&gpu, bytemuck::cast_slice(&ids));
        let b_dedup = buf_bytes(&gpu, &vec![0u8; (1 + m_batch * k_exp * (2 + m_batch)) * 4]);
        let p_dedup = pipe_ink_op_m(&gpu, OP_ROUTER_DEDUP, m_batch as u32, &b_ids, &b_dedup, &dummy, &dummy, &dummy, &dummy).unwrap();
        gpu.run(&p_dedup, &ink_op_push(OP_ROUTER_DEDUP, (m_batch * k_exp) as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1).unwrap();

        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_tok));
        let bs = buf_f32(&gpu, &sa_tok);
        let brw = buf_f32(&gpu, &rw);
        let bo = buf_f32(&gpu, &vec![0.0; m_batch * k_exp * rows]);
        let p_gu = pipe_id_misc_m(&gpu, fmt_id, m_batch as u32, &bc, &bp, &ba, &bs, &b_dedup, &brw, &bo).unwrap();
        let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 0 };
        gpu.run_items(&[Item::Dispatch2(&p_gu, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), (m_batch * k_exp) as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, m_batch * k_exp * rows);

        let cpb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_CODES).map(|(_,_,l)| *l as usize).sum();
        let ppb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_PARAMS).map(|(_,_,l)| *l as usize).sum();
        let exp_c = rows * nb * cpb;
        let exp_p = rows * nb * ppb;
        for slot in 0..m_batch * k_exp {
            let eid = ids[slot] as usize;
            let tok = slot / k_exp;
            let want = quant::gemv_ref(canon, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_tok[tok]);
            assert_close(&format!("misc_dedup {canon:?} gu slot {slot}"), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }

        let mut q8_sl = Vec::new();
        let mut sa_sl = Vec::new();
        let mut xq_sl = Vec::new();
        for slot in 0..m_batch * k_exp {
            let x: Vec<f32> = (0..k).map(|i| (((i + slot * 11) as f32) * 0.05).cos()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_sl.extend_from_slice(&q8);
            sa_sl.extend_from_slice(&sa);
            xq_sl.push(xq);
        }
        let ba2 = buf_bytes(&gpu, bytemuck::cast_slice(&q8_sl));
        let bs2 = buf_f32(&gpu, &sa_sl);
        let p_dn = pipe_id_misc_m(&gpu, fmt_id, m_batch as u32, &bc, &bp, &ba2, &bs2, &b_dedup, &brw, &bo).unwrap();
        let pc_dn = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 1 };
        gpu.run_items(&[Item::Dispatch2(&p_dn, bytemuck::bytes_of(&pc_dn), (rows as u32).div_ceil(8), (m_batch * k_exp) as u32, true)], 1).unwrap();
        let got_dn = read_f32(&gpu, &bo, m_batch * k_exp * rows);
        for slot in 0..m_batch * k_exp {
            let eid = ids[slot] as usize;
            let mut want = quant::gemv_ref(canon, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_sl[slot]);
            for v in &mut want { *v *= rw[slot]; }
            assert_close(&format!("misc_dedup {canon:?} dn slot {slot}"), &got_dn[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
    }

    // 3. Causal M=4 OP_SHORT_CONV + conv_snap[0..4] exact rollback match vs 4 sequential M=1 runs
    {
        let m_batch = 4usize;
        let ch = 64usize;
        let snap_stride = ch * 3;
        let inp: Vec<f32> = (0..m_batch * ch).map(|i| ((i as f32) * 0.13).sin()).collect();
        let cw: Vec<f32> = (0..ch * 4).map(|i| ((i as f32) * 0.07).cos() * 0.25).collect();
        let res: Vec<f32> = (0..m_batch * ch).map(|i| ((i as f32) * 0.19).sin() * 0.5).collect();
        let init_st: Vec<f32> = (0..ch * 3).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();

        let b_in = buf_f32(&gpu, &inp);
        let b_cw = buf_f32(&gpu, &cw);
        let b_res = buf_f32(&gpu, &res);
        let b_out = buf_f32(&gpu, &vec![0.0; m_batch * ch]);
        let mut st_buf = vec![0.0f32; (m_batch + 1) * snap_stride];
        st_buf[..snap_stride].copy_from_slice(&init_st);
        let b_st = buf_f32(&gpu, &st_buf);

        let p_conv = pipe_ink_op_m(&gpu, OP_SHORT_CONV, m_batch as u32, &b_in, &b_cw, &dummy, &b_st, &b_res, &b_out).unwrap();
        let sc = 1.0 / 5.0f32.sqrt();
        gpu.run(&p_conv, &ink_op_push(OP_SHORT_CONV, ch as u32, 0, 0, 2, snap_stride as u32, sc, 0.0), (ch as u32).div_ceil(256), 1).unwrap();
        let got_out = read_f32(&gpu, &b_out, m_batch * ch);
        let got_st = read_f32(&gpu, &b_st, (m_batch + 1) * snap_stride);

        // Sequential CPU reference for all 4 steps + verify every snapshot m=0..3
        let mut ref_st = init_st.clone();
        for m in 0..m_batch {
            let mut want_m = vec![0.0f32; ch];
            for c in 0..ch {
                let s = &mut ref_st[c * 3..c * 3 + 3];
                let x3 = inp[m * ch + c];
                let w = &cw[c * 4..c * 4 + 4];
                let y = s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + x3 * w[3];
                want_m[c] = (x3 + y) * sc + res[m * ch + c];
                s[0] = s[1]; s[1] = s[2]; s[2] = x3;
            }
            assert_close(&format!("short_conv M=4 out[{m}]"), &got_out[m * ch..(m + 1) * ch], &want_m, 1e-5);
            assert_close(&format!("short_conv M=4 snap[{m}]"), &got_st[(m + 1) * snap_stride..(m + 2) * snap_stride], &ref_st, 1e-6);
        }
    }

    // 4. Batched M=4 ink_kv_prep_m + ink_attn_m causal mask vs 4 sequential M=1 steps
    {
        let m_batch = 4usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let n_rel = 16usize;
        let ring_len = 16usize;
        let kvw2 = (nkv * hd) / 2;
        let kv_dim = nkv * hd;
        let snap_stride = kv_dim * 3 * 2; // K + V conv states

        let k_raw: Vec<f32> = (0..m_batch * kv_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        let v_raw: Vec<f32> = (0..m_batch * kv_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        let k_cw: Vec<f32> = (0..kv_dim * 4).map(|i| ((i as f32) * 0.11).sin() * 0.1).collect();
        let v_cw: Vec<f32> = (0..kv_dim * 4).map(|i| ((i as f32) * 0.13).cos() * 0.1).collect();
        let qv: Vec<f32> = (0..m_batch * nh * hd).map(|i| ((i as f32) * 0.03).sin()).collect();
        let rv: Vec<f32> = (0..m_batch * nh * n_rel).map(|i| ((i as f32) * 0.17).cos()).collect();
        let rel_bias: Vec<f32> = (0..16 * n_rel).map(|i| ((i as f32) * 0.09).sin() * 0.2).collect();
        let sinks: Vec<f32> = (0..m_batch * nh).map(|i| 0.1 * (i % nh) as f32).collect();

        // Batched M=4 run starting at pos0 = 0
        let b_kr = buf_f32(&gpu, &k_raw);
        let b_vr = buf_f32(&gpu, &v_raw);
        let b_kcw = buf_f32(&gpu, &k_cw);
        let b_vcw = buf_f32(&gpu, &v_cw);
        let b_st = buf_f32(&gpu, &vec![0.0; (m_batch + 1) * snap_stride]);
        let b_kc = buf_bytes(&gpu, &vec![0u8; ring_len * kvw2 * 4]);
        let b_vc = buf_bytes(&gpu, &vec![0u8; ring_len * kvw2 * 4]);
        let b_fr = buf_bytes(&gpu, bytemuck::cast_slice(&[0u32, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]));
        let b_q = buf_f32(&gpu, &qv);
        let b_r = buf_f32(&gpu, &rv);
        let b_rb = buf_f32(&gpu, &rel_bias);
        let b_sk = buf_f32(&gpu, &sinks);
        let b_out = buf_f32(&gpu, &vec![0.0; m_batch * nh * hd]);

        let p_kvp = pipe_ink_kv_prep_m(&gpu, m_batch as u32, &b_kr, &b_vr, &b_kcw, &b_vcw, &dummy, &dummy, &b_st, &b_kc, &b_vc, &b_fr).unwrap();
        let pc_kvp = PcInkKvPrep {
            k_st_off: 0, v_st_off: (kv_dim * 3) as u32, has_dyn: 0, ring_mask: (ring_len - 1) as u32,
            slot_base: 0, n_kv: nkv as u32, conv_sc: 1.0 / 5.0f32.sqrt(), qk_clip: 22.627417, eps: 1e-6,
            snap_stride: snap_stride as u32,
        };
        let p_att = pipe_ink_attn_spec(&gpu, 1, &b_q, &b_r, &b_kc, &b_vc, &b_rb, &b_sk, &b_out, &b_fr, &dummy, &dummy, &dummy).unwrap();
        let pc_att = PcInkAttn {
            op: 1, use_frame: 1, pos: 0, ring_mask: (ring_len - 1) as u32, window: 16, extent: 16,
            slot_base: 0, n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale: 1.0 / (hd as f32).sqrt(),
        };
        gpu.run_items(&[
            Item::Dispatch2(&p_kvp, bytemuck::bytes_of(&pc_kvp), (2 * nkv) as u32, 1, true),
            Item::Dispatch2(&p_att, bytemuck::bytes_of(&pc_att), nh as u32, m_batch as u32, true),
        ], 1).unwrap();
        let got = read_f32(&gpu, &b_out, m_batch * nh * hd);

        // Compare against 4 sequential M=1 runs
        let b_st1 = buf_f32(&gpu, &vec![0.0; snap_stride]);
        let b_kc1 = buf_bytes(&gpu, &vec![0u8; ring_len * kvw2 * 4]);
        let b_vc1 = buf_bytes(&gpu, &vec![0u8; ring_len * kvw2 * 4]);
        let b_out1 = buf_f32(&gpu, &vec![0.0; nh * hd]);
        for m in 0..m_batch {
            let b_kr1 = buf_f32(&gpu, &k_raw[m * kv_dim..(m + 1) * kv_dim]);
            let b_vr1 = buf_f32(&gpu, &v_raw[m * kv_dim..(m + 1) * kv_dim]);
            let b_q1 = buf_f32(&gpu, &qv[m * nh * hd..(m + 1) * nh * hd]);
            let b_r1 = buf_f32(&gpu, &rv[m * nh * n_rel..(m + 1) * nh * n_rel]);
            let b_sk1 = buf_f32(&gpu, &sinks[m * nh..(m + 1) * nh]);
            let b_fr1 = buf_bytes(&gpu, bytemuck::cast_slice(&[m as u32, 1.0f32.to_bits()]));
            let p1 = pipe_ink_kv_prep(&gpu, &b_kr1, &b_vr1, &b_kcw, &b_vcw, &dummy, &dummy, &b_st1, &b_kc1, &b_vc1, &b_fr1).unwrap();
            let pa1 = pipe_ink_attn_spec(&gpu, 1, &b_q1, &b_r1, &b_kc1, &b_vc1, &b_rb, &b_sk1, &b_out1, &b_fr1, &dummy, &dummy, &dummy).unwrap();
            let pc1 = PcInkKvPrep { snap_stride: 0, ..pc_kvp };
            gpu.run_items(&[
                Item::Dispatch2(&p1, bytemuck::bytes_of(&pc1), (2 * nkv) as u32, 1, true),
                Item::Dispatch2(&pa1, bytemuck::bytes_of(&pc_att), nh as u32, 1, true),
            ], 1).unwrap();
            let want = read_f32(&gpu, &b_out1, nh * hd);
            assert_close(&format!("batched kv_prep+attn tok {m}"), &got[m * nh * hd..(m + 1) * nh * hd], &want, 1e-5);
        }
    }

    // 5. Batched M=4 K-quant (Q4_K & Q6_K) contiguous output (tests ANV no-spill for lm_head!)
    for canon in [Canonical::Q4K, Canonical::Q6K] {
        let m_batch = 4usize;
        let rows = 32usize;
        let k = 512usize;
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0x5555 + bb as u64);
        for blk in raw.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.02 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            if canon == Canonical::Q6K {
                blk[208..210].copy_from_slice(&d);
            } else {
                blk[0..2].copy_from_slice(&d);
                let dm = half::f16::from_f32(0.015 * ((blk[2] & 7) + 1) as f32).to_le_bytes();
                blk[2..4].copy_from_slice(&dm);
            }
        }
        let (codes, params) = split_streams(canon, &raw);
        let mut q8_all = Vec::new();
        let mut sa_all = Vec::new();
        let mut want_all = Vec::new();
        for m in 0..m_batch {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 29) as f32) * 0.04).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_all.extend_from_slice(&q8);
            sa_all.extend_from_slice(&sa);
            want_all.extend_from_slice(&quant::gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xq));
        }
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_all));
        let bs = buf_f32(&gpu, &sa_all);
        let bo = buf_f32(&gpu, &vec![0.0; m_batch * rows]);
        let pipe = pipe_kq_contig_m(&gpu, canon, m_batch as u32, &bc, &bp, &ba, &bs, &bo).unwrap();
        let pc = [rows as u32, nb as u32];
        gpu.run(&pipe, bytemuck::cast_slice(&pc), (rows as u32).div_ceil(8), 1).unwrap();
        assert_close(&format!("gemv_kq {canon:?} M=4"), &read_f32(&gpu, &bo, m_batch * rows), &want_all, 1e-4);
    }

    // 6. Batched M=4 OP_GEMV_F32 + OP_LOOP_CTRL_UP single-sweep weight reuse
    {
        let m_batch = 4usize;
        let n = 128usize;
        let r = 64usize;
        let wd: Vec<f32> = (0..r * 2 * n).map(|i| ((i as f32) * 0.03).sin() * 0.05).collect();
        let wg: Vec<f32> = (0..n * r).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
        let wf: Vec<f32> = (0..n * r).map(|i| ((i as f32) * 0.09).sin() * 0.1).collect();
        let gin: Vec<f32> = (0..m_batch * 2 * n).map(|i| ((i as f32) * 0.07).sin()).collect();
        let cur: Vec<f32> = (0..m_batch * n).map(|i| ((i as f32) * 0.11).cos()).collect();
        let msg: Vec<f32> = (0..m_batch * 4 * n).map(|i| ((i as f32) * 0.13).sin()).collect();

        let b_wd = buf_f32(&gpu, &wd);
        let b_wg = buf_f32(&gpu, &wg);
        let b_wf = buf_f32(&gpu, &wf);
        let b_gin = buf_f32(&gpu, &gin);
        let b_h = buf_f32(&gpu, &vec![0.0; m_batch * r]);
        let b_cur = buf_f32(&gpu, &cur);
        let b_msg = buf_f32(&gpu, &msg);
        let b_out = buf_f32(&gpu, &vec![0.0; m_batch * n]);

        let p_dn = pipe_ink_op_m(&gpu, OP_GEMV_F32, m_batch as u32, &b_wd, &b_gin, &b_h, &dummy, &dummy, &dummy).unwrap();
        let p_up = pipe_ink_op_m(&gpu, OP_LOOP_CTRL_UP, m_batch as u32, &b_wg, &b_wf, &b_h, &b_cur, &b_msg, &b_out).unwrap();
        gpu.run_items(&[
            Item::Dispatch(&p_dn, &ink_op_push(OP_GEMV_F32, r as u32, (2 * n) as u32, 0, 1, (2 * n) as u32, 0.0, 0.0), r as u32),
            Item::Dispatch(&p_up, &ink_op_push(OP_LOOP_CTRL_UP, n as u32, 0, n as u32, 0, 1 | (1 << 16), 0.0, 0.0), (n as u32).div_ceil(16)),
        ], 1).unwrap();
        let got = read_f32(&gpu, &b_out, m_batch * n);
        for m in 0..m_batch {
            let h: Vec<f32> = (0..r).map(|row| wd[row * 2 * n..(row + 1) * 2 * n].iter().zip(&gin[m * 2 * n..(m + 1) * 2 * n]).map(|(a, b)| a * b).sum()).collect();
            let want: Vec<f32> = (0..n).map(|row| {
                let g: f32 = wg[row * r..(row + 1) * r].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>().tanh();
                let f: f32 = wf[row * r..(row + 1) * r].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>().tanh();
                let cv = cur[m * n + row];
                let mv = msg[m * 4 * n + n + row];
                (cv - f * cv) + g * mv
            }).collect();
            assert_close(&format!("loop_ctrl M=4 tok {m}"), &got[m * n..(m + 1) * n], &want, 1e-5);
        }
    }
}

#[test]
fn prefill_gemm_and_moe_group_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let dummy = buf_f32(&gpu, &[0.0; 16]);
    let buf_bytes = |gpu: &Gpu, data: &[u8]| -> Buf {
        let b = gpu.alloc((data.len().max(4) as u64).next_multiple_of(4)).unwrap();
        if !data.is_empty() { gpu.write_buf(&b, data).unwrap(); }
        b
    };
    let quant_q8 = |x: &[f32]| -> (Vec<i32>, Vec<f32>, Vec<f32>) {
        let (q, sa) = quantize_acts(x);
        let mut words = vec![0u32; x.len() / 4];
        let mut xq = vec![0.0f32; x.len()];
        for (i, &v) in q.iter().enumerate() {
            words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
            xq[i] = v as f32 * sa[i / 32];
        }
        (words.into_iter().map(|w| w as i32).collect(), sa, xq)
    };

    // Non-multiple-of-64 T and rows to stress all partial tile boundary checks!
    let n_tok = 77usize;

    // 1. gemm_q8 (rows=147, k=512, T=77)
    {
        let rows = 147usize;
        let k = 512usize;
        let nb = k / 32;
        let raw = det_bytes(rows * nb * 34, 0xA001);
        let mut codes = Vec::with_capacity(rows * nb * 32);
        let mut params = Vec::with_capacity(rows * nb * 2);
        for blk in raw.chunks_exact(34) {
            let d = half::f16::from_f32(0.02 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            params.extend_from_slice(&d);
            codes.extend_from_slice(&blk[2..34]);
        }
        let mut q8_all = Vec::new();
        let mut sa_all = Vec::new();
        let mut want_all = Vec::new();
        for m in 0..n_tok {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 17) as f32) * 0.03).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_all.extend_from_slice(&q8);
            sa_all.extend_from_slice(&sa);
            want_all.extend_from_slice(&quant::gemv_ref(Canonical::Q8, &codes, &params, rows as u64, k as u64, &xq));
        }
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_all));
        let bs = buf_f32(&gpu, &sa_all);
        let bo = buf_f32(&gpu, &vec![0.0; n_tok * rows]);
        let pipe = pipe_gemm_q8(&gpu, &bc, &bp, &ba, &bs, &bo).unwrap();
        let pc = PcGemm { n_rows: rows as u32, n_blocks: nb as u32, n_tok: n_tok as u32, pad: 0 };
        let tn_q8 = gemm_q8_tile_n(&gpu);
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(tn_q8), (n_tok as u32).div_ceil(64), true)], 1).unwrap();
        assert_close("gemm_q8", &read_f32(&gpu, &bo, n_tok * rows), &want_all, 1e-4);
    }

    // 2. gemm_kq + pipe_kq_contig_m across Q2K, Q3K, Q4K, Q5K, Q6K (rows=131, k=512, T=77)
    for canon in [Canonical::Q2K, Canonical::Q3K, Canonical::Q4K, Canonical::Q5K, Canonical::Q6K] {
        let rows = 131usize;
        let k = 512usize;
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0xB000 + bb as u64);
        for blk in raw.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.02 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            let dm = half::f16::from_f32(0.015 * ((blk[2] & 7) + 1) as f32).to_le_bytes();
            match canon {
                Canonical::Q2K => {
                    blk[80..82].copy_from_slice(&d);
                    blk[82..84].copy_from_slice(&dm);
                }
                Canonical::Q3K => blk[108..110].copy_from_slice(&d),
                Canonical::Q6K => blk[208..210].copy_from_slice(&d),
                _ => {
                    blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&dm);
                }
            }
        }
        let (codes, params) = split_streams(canon, &raw);
        let mut q8_all = Vec::new();
        let mut sa_all = Vec::new();
        let mut want_all = Vec::new();
        for m in 0..n_tok {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 23) as f32) * 0.04).cos()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_all.extend_from_slice(&q8);
            sa_all.extend_from_slice(&sa);
            want_all.extend_from_slice(&quant::gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xq));
        }
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_all));
        let bs = buf_f32(&gpu, &sa_all);
        let bo = buf_f32(&gpu, &vec![0.0; n_tok * rows]);
        let pipe = pipe_gemm_kq(&gpu, canon, &bc, &bp, &ba, &bs, &bo).unwrap();
        let pc = PcGemm { n_rows: rows as u32, n_blocks: nb as u32, n_tok: n_tok as u32, pad: 0 };
        gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(64), (n_tok as u32).div_ceil(64), true)], 1).unwrap();
        assert_close(&format!("gemm_kq {canon:?}"), &read_f32(&gpu, &bo, n_tok * rows), &want_all, 1e-4);
    }

    // 3. OP_MOE_GROUP + gemm_nvfp4_moe (T=77 -> 616 slots, n_exp=8 -> ~77 hits/exp stresses >64 multi-tile!)
    {
        let k_exp = 8usize;
        let n_slots = n_tok * k_exp;
        let n_exp = 8usize;
        let rows = 131usize;
        let k = 256usize;
        let nb64 = k / 64;
        let codes = det_bytes(n_exp * rows * nb64 * 32, 0xC0DE);
        let mut params = vec![0u8; n_exp * rows * nb64 * 4];
        for (i, b) in params.iter_mut().enumerate() { *b = 0x30 + (i as u8 & 7); }
        let w_scale: Vec<f32> = (0..n_exp).map(|e| 0.5 + 0.05 * e as f32).collect();
        let mut ids = Vec::with_capacity(n_slots);
        for m in 0..n_tok {
            for j in 0..k_exp {
                ids.push(((m * 3 + j) % n_exp) as u32);
            }
        }
        let rw: Vec<f32> = (0..n_slots).map(|i| 0.4 + 0.1 * (i % 7) as f32).collect();
        let mut q8_tok = Vec::new();
        let mut sa_tok = Vec::new();
        let mut xq_tok = Vec::new();
        for m in 0..n_tok {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 13) as f32) * 0.05).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_tok.extend_from_slice(&q8);
            sa_tok.extend_from_slice(&sa);
            xq_tok.push(xq);
        }
        let max_tiles = 128 + n_slots / 32 + 1;
        let b_ids = buf_bytes(&gpu, bytemuck::cast_slice(&ids));
        let b_tiles = buf_u32(&gpu, &vec![0u32; 1 + max_tiles * 3]);
        let b_sorted = buf_u32(&gpu, &vec![0u32; n_slots]);
        let p_grp = pipe_ink_op_spec(&gpu, OP_MOE_GROUP, &b_ids, &b_tiles, &dummy, &b_sorted, &dummy, &dummy).unwrap();
        gpu.run(&p_grp, &ink_op_push(OP_MOE_GROUP, n_slots as u32, 32, 0, 0, 0, 0.0, 0.0), 1, 1).unwrap();

        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_tok));
        let bs = buf_f32(&gpu, &sa_tok);
        let bws = buf_f32(&gpu, &w_scale);
        let brw = buf_f32(&gpu, &rw);
        let bo = buf_f32(&gpu, &vec![0.0; n_slots * rows]);
        let p_gu = pipe_gemm_nvfp4_moe(&gpu, &bc, &bp, &ba, &bs, &b_tiles, &b_sorted, &bws, &brw, &bo).unwrap();
        let pc = PcNvfp4Id { n_rows: rows as u32, n_blocks64: nb64 as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 0 };
        let tn_nv = gemm_nvfp4_tile_n(&gpu);
        gpu.run_items(&[Item::Dispatch2(&p_gu, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(tn_nv), max_tiles as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, n_slots * rows);
        let exp_c = rows * nb64 * 32;
        let exp_p = rows * nb64 * 4;
        for slot in (0..n_slots).step_by(7) {
            let eid = ids[slot] as usize;
            let tok = slot / k_exp;
            let mut want = quant::gemv_ref(Canonical::Nvfp4, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_tok[tok]);
            for v in &mut want { *v *= w_scale[eid]; }
            assert_close(&format!("gemm_nvfp4_moe gu slot {slot}"), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }

        // Down mode (apply_rw=1, per-slot activations)
        let mut q8_sl = Vec::new();
        let mut sa_sl = Vec::new();
        let mut xq_sl = Vec::new();
        for slot in 0..n_slots {
            let x: Vec<f32> = (0..k).map(|i| (((i + slot * 7) as f32) * 0.04).cos()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_sl.extend_from_slice(&q8);
            sa_sl.extend_from_slice(&sa);
            xq_sl.push(xq);
        }
        let ba2 = buf_bytes(&gpu, bytemuck::cast_slice(&q8_sl));
        let bs2 = buf_f32(&gpu, &sa_sl);
        let p_dn = pipe_gemm_nvfp4_moe(&gpu, &bc, &bp, &ba2, &bs2, &b_tiles, &b_sorted, &bws, &brw, &bo).unwrap();
        let pc_dn = PcNvfp4Id { apply_rw: 1, ..pc };
        gpu.run_items(&[Item::Dispatch2(&p_dn, bytemuck::bytes_of(&pc_dn), (rows as u32).div_ceil(tn_nv), max_tiles as u32, true)], 1).unwrap();
        let got_dn = read_f32(&gpu, &bo, n_slots * rows);
        for slot in (0..n_slots).step_by(7) {
            let eid = ids[slot] as usize;
            let mut want = quant::gemv_ref(Canonical::Nvfp4, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_sl[slot]);
            for v in &mut want { *v *= w_scale[eid] * rw[slot]; }
            assert_close(&format!("gemm_nvfp4_moe dn slot {slot}"), &got_dn[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
    }

    // 4. OP_MOE_GROUP + gemm_misc_moe across all supported non-NVFP4 formats (T=41 -> 328 slots)
    let tv = kernels::tables_u32();
    let btab = buf_bytes(&gpu, bytemuck::cast_slice(&tv));
    for (fmt_id, canon, k) in [
        (MISC_Q5_0, Canonical::Q5_0, 256usize),
        (MISC_IQ4_NL, Canonical::Iq4Nl, 256usize),
        (MISC_IQ4_XS, Canonical::Iq4Xs, 512usize),
        (MISC_Q4_K, Canonical::Q4K, 512usize),
        (MISC_Q5_K, Canonical::Q5K, 512usize),
        (MISC_Q8_0, Canonical::Q8, 256usize),
        (MISC_Q6_K, Canonical::Q6K, 512usize),
        (MISC_Q2_K, Canonical::Q2K, 512usize),
        (MISC_IQ3_S, Canonical::Iq3S, 512usize),
        (MISC_Q3_K, Canonical::Q3K, 512usize),
        (MISC_Q4_0, Canonical::Q4_0, 256usize),
        (MISC_Q4_1, Canonical::Q4_1, 256usize),
        (MISC_Q5_1, Canonical::Q5_1, 256usize),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs, 512usize),
        (MISC_IQ2_S, Canonical::Iq2S, 512usize),
        (MISC_IQ2_XS, Canonical::Iq2Xs, 512usize),
        (MISC_IQ2_XXS, Canonical::Iq2Xxs, 512usize),
        (MISC_IQ1_S, Canonical::Iq1S, 512usize),
        (MISC_IQ1_M, Canonical::Iq1M, 512usize),
    ] {
        let t_m = 41usize;
        let k_exp = 8usize;
        let n_slots = t_m * k_exp;
        let n_exp = 10usize;
        let rows = 73usize;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = k / be;
        let mut raw = det_bytes(n_exp * rows * nb * bb, 0xD000 + fmt_id as u64);
        for blk in raw.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.03 * ((blk[0] & 7) + 1) as f32).to_le_bytes();
            let dm = half::f16::from_f32(0.02 * ((blk[2] & 7) + 1) as f32).to_le_bytes();
            if canon == Canonical::Q6K || canon == Canonical::Q3K {
                blk[bb - 2..bb].copy_from_slice(&d);
            } else if canon == Canonical::Q2K {
                blk[80..82].copy_from_slice(&d);
                blk[82..84].copy_from_slice(&dm);
            } else {
                blk[0..2].copy_from_slice(&d);
                if matches!(canon, Canonical::Q4K | Canonical::Q5K) {
                    blk[2..4].copy_from_slice(&dm);
                }
                if canon == Canonical::Iq1M {
                    let d_bits = half::f16::from_f32(0.03 * ((blk[2] & 7) + 1) as f32).to_bits();
                    for (i, off) in [49usize, 51, 53, 55].into_iter().enumerate() {
                        let nib = ((d_bits >> (4 * i)) & 0xF) as u8;
                        blk[off] = (blk[off] & 0x0F) | (nib << 4);
                    }
                }
            }
        }
        let (codes, params) = split_streams(canon, &raw);
        let mut ids = Vec::with_capacity(n_slots);
        for m in 0..t_m {
            for j in 0..k_exp { ids.push(((m * 3 + j) % n_exp) as u32); }
        }
        let rw: Vec<f32> = (0..n_slots).map(|i| 0.5 + 0.1 * (i % 7) as f32).collect();
        let mut q8_tok = Vec::new();
        let mut sa_tok = Vec::new();
        let mut xq_tok = Vec::new();
        for m in 0..t_m {
            let x: Vec<f32> = (0..k).map(|i| (((i + m * 19) as f32) * 0.04).sin()).collect();
            let (q8, sa, xq) = quant_q8(&x);
            q8_tok.extend_from_slice(&q8);
            sa_tok.extend_from_slice(&sa);
            xq_tok.push(xq);
        }
        let max_tiles = 128 + n_slots / 32 + 1;
        let b_ids = buf_bytes(&gpu, bytemuck::cast_slice(&ids));
        let b_tiles = buf_u32(&gpu, &vec![0u32; 1 + max_tiles * 3]);
        let b_sorted = buf_u32(&gpu, &vec![0u32; n_slots]);
        let p_grp = pipe_ink_op_spec(&gpu, OP_MOE_GROUP, &b_ids, &b_tiles, &dummy, &b_sorted, &dummy, &dummy).unwrap();
        gpu.run(&p_grp, &ink_op_push(OP_MOE_GROUP, n_slots as u32, 32, 0, 0, 0, 0.0, 0.0), 1, 1).unwrap();

        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let ba = buf_bytes(&gpu, bytemuck::cast_slice(&q8_tok));
        let bs = buf_f32(&gpu, &sa_tok);
        let brw = buf_f32(&gpu, &rw);
        let bo = buf_f32(&gpu, &vec![0.0; n_slots * rows]);
        let p_gu = pipe_gemm_misc_moe(&gpu, fmt_id, &bc, &bp, &ba, &bs, &b_tiles, &b_sorted, &brw, &bo, 0, &btab).unwrap();
        let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 0 };
        gpu.run_items(&[Item::Dispatch2(&p_gu, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(64), max_tiles as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &bo, n_slots * rows);
        let cpb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_CODES).map(|(_,_,l)| *l as usize).sum();
        let ppb: usize = segments(canon).iter().filter(|(s,_,_)| *s == STREAM_PARAMS).map(|(_,_,l)| *l as usize).sum();
        let exp_c = rows * nb * cpb;
        let exp_p = rows * nb * ppb;
        for slot in (0..n_slots).step_by(11) {
            let eid = ids[slot] as usize;
            let tok = slot / k_exp;
            let want = quant::gemv_ref(canon, &codes[eid * exp_c..(eid + 1) * exp_c], &params[eid * exp_p..(eid + 1) * exp_p], rows as u64, k as u64, &xq_tok[tok]);
            assert_close(&format!("gemm_misc_moe {canon:?} gu slot {slot}"), &got[slot * rows..(slot + 1) * rows], &want, 1e-4);
        }
    }
}

#[test]
fn ink_attn_prefill_matches_scalar_ref() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return,
    };
    let nh = 6usize;
    let nkv = 2usize;
    let hd = 128usize;
    let n_rel = 16usize;
    let ring = 256usize;
    let kvw2 = (nkv * hd) / 2;
    let extent = 64usize;
    let window = 48usize;
    let kq_scale = 1.0f32 / (hd as f32).sqrt();
    let dummy = buf_f32(&gpu, &[0.0; 16]);

    // Populate KV cache ring [0..ring] with deterministic f16 pairs
    let mut k_f16 = vec![0u32; ring * kvw2];
    let mut v_f16 = vec![0u32; ring * kvw2];
    for i in 0..ring * kvw2 {
        let a = ((i as f32) * 0.13).sin() * 0.5;
        let b = ((i as f32) * 0.17 + 1.0).cos() * 0.5;
        let ha = half::f16::from_f32(a).to_bits() as u32;
        let hb = half::f16::from_f32(b).to_bits() as u32;
        k_f16[i] = ha | (hb << 16);
        let c = ((i as f32) * 0.11 + 2.0).sin() * 0.5;
        let d = ((i as f32) * 0.19 - 0.5).cos() * 0.5;
        let hc = half::f16::from_f32(c).to_bits() as u32;
        let hd_ = half::f16::from_f32(d).to_bits() as u32;
        v_f16[i] = hc | (hd_ << 16);
    }
    let rel_bias: Vec<f32> = (0..extent * n_rel).map(|i| ((i as f32) * 0.23).sin() * 0.3).collect();
    let bk = buf_u32(&gpu, &k_f16);
    let bv = buf_u32(&gpu, &v_f16);
    let brb = buf_f32(&gpu, &rel_bias);

    for &(t_tok, base_pos) in &[(1usize, 0u32), (17, 10), (73, 40)] {
        let q: Vec<f32> = (0..t_tok * nh * hd).map(|i| ((i as f32) * 0.07).cos() * 0.6).collect();
        let r: Vec<f32> = (0..t_tok * nh * n_rel).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
        let sinks: Vec<f32> = (0..t_tok * nh).map(|i| ((i as f32) * 0.31).sin() * 0.2).collect();
        let bq = buf_f32(&gpu, &q);
        let br = buf_f32(&gpu, &r);
        let bsk = buf_f32(&gpu, &sinks);
        let bfr = buf_u32(&gpu, &[base_pos, 0, 0, 0]);
        let bo_ref = buf_f32(&gpu, &vec![0.0; t_tok * nh * hd]);
        let bo_pre = buf_f32(&gpu, &vec![0.0; t_tok * nh * hd]);

        let p_ref = pipe_ink_attn_spec(&gpu, 1, &bq, &br, &bk, &bv, &brb, &bsk, &bo_ref, &bfr, &dummy, &dummy, &dummy).unwrap();
        let pc_ref = PcInkAttn {
            op: 1, use_frame: 1, pos: 0, ring_mask: (ring - 1) as u32, window: window as u32,
            extent: extent as u32, slot_base: 0, n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale,
        };
        gpu.run_items(&[Item::Dispatch2(&p_ref, bytemuck::bytes_of(&pc_ref), nh as u32, t_tok as u32, true)], 1).unwrap();
        let want = read_f32(&gpu, &bo_ref, t_tok * nh * hd);

        let p_pre = pipe_ink_attn_prefill(&gpu, &bq, &br, &bk, &bv, &brb, &bsk, &bo_pre, &bfr, &dummy, &dummy, &dummy).unwrap();
        let br_step = if gpu.coop_mat_f16 && gpu.coop_mat_i8_rdna3 { 64u32 } else { 16u32 };
        let pc_pre = PcInkAttn { pos: t_tok as u32, ..pc_ref };
        gpu.run_items(&[Item::Dispatch2(&p_pre, bytemuck::bytes_of(&pc_pre), nh as u32, (t_tok as u32).div_ceil(br_step), true)], 1).unwrap();
        let got = read_f32(&gpu, &bo_pre, t_tok * nh * hd);

        assert_close(&format!("ink_attn_prefill T={t_tok} pos={base_pos}"), &got, &want, 2e-3);

        // Also verify op=2 (fused sigmoid(gate)*out -> Q8 + SA) against scalar ink_attn!
        let gate: Vec<f32> = (0..t_tok * nh * hd).map(|i| ((i as f32) * 0.05 - 0.3).sin() * 1.5).collect();
        let bgate = buf_f32(&gpu, &gate);
        let n_grp = t_tok * nh * 4;
        let bq8_ref = buf_u32(&gpu, &vec![0u32; n_grp * 8]);
        let bsa_ref = buf_f32(&gpu, &vec![0.0; n_grp]);
        let bq8_pre = buf_u32(&gpu, &vec![0u32; n_grp * 8]);
        let bsa_pre = buf_f32(&gpu, &vec![0.0; n_grp]);
        let p_ref2 = pipe_ink_attn_spec(&gpu, 2, &bq, &br, &bk, &bv, &brb, &bsk, &bo_ref, &bfr, &bgate, &bq8_ref, &bsa_ref).unwrap();
        let pc_ref2 = PcInkAttn { op: 2, ..pc_ref };
        gpu.run_items(&[Item::Dispatch2(&p_ref2, bytemuck::bytes_of(&pc_ref2), nh as u32, t_tok as u32, true)], 1).unwrap();
        let p_pre2 = pipe_ink_attn_prefill(&gpu, &bq, &br, &bk, &bv, &brb, &bsk, &bo_pre, &bfr, &bgate, &bq8_pre, &bsa_pre).unwrap();
        let pc_pre2 = PcInkAttn { op: 2, pos: t_tok as u32, ..pc_ref };
        gpu.run_items(&[Item::Dispatch2(&p_pre2, bytemuck::bytes_of(&pc_pre2), nh as u32, (t_tok as u32).div_ceil(br_step), true)], 1).unwrap();
        let deq = |q8b: &Buf, sab: &Buf| -> Vec<f32> {
            let mut q8 = vec![0u8; n_grp * 32];
            gpu.read_buf(q8b, &mut q8).unwrap();
            let sa = read_f32(&gpu, sab, n_grp);
            let mut out = vec![0.0f32; n_grp * 32];
            for g in 0..n_grp {
                for j in 0..32 {
                    out[g * 32 + j] = (q8[g * 32 + j] as i8) as f32 * sa[g];
                }
            }
            out
        };
        assert_close(&format!("ink_attn_prefill op2 T={t_tok} pos={base_pos}"), &deq(&bq8_pre, &bsa_pre), &deq(&bq8_ref, &bsa_ref), 1.5e-2);
    }
}

#[test]
fn ink_situ_handles_large_inputs_and_expert_scales() {
    let Some(gpu) = try_vk_gpu() else { return };
    let dummy = buf_f32(&gpu, &[0.0; 4]);
    let n_ff = 64usize;
    let n_grp = (n_ff / 32) as u32;
    let ids_data = [3u32, 127, 0, 11, 64, 45, 99, 21];
    let scales: Vec<f32> = (0..128).map(|i| 4.0e-5 + i as f32 * 1.0e-7).collect();
    let mut gu = vec![0.0f32; 8 * 2 * n_ff];
    for i in 0..gu.len() {
        let sign = if i % 7 < 3 { -1.0 } else { 1.0 };
        gu[i] = match i % 9 {
            0 => sign * 55000.0,
            1 => sign * 27000.0,
            _ => (i as f32 * 0.17).sin() * 120.0,
        };
    }
    let gb0 = buf_f32(&gpu, &gu);
    let gb1 = buf_f32(&gpu, &scales);
    let gb2 = buf_u32(&gpu, &ids_data);
    let gb3 = gpu.alloc((8 * n_ff) as u64).unwrap();
    let gb4 = buf_f32(&gpu, &vec![0.0; 8 * n_grp as usize]);
    let pipe = pipe_ink_op(&gpu, &gb0, &gb1, &gb2, &gb3, &gb4, &dummy).unwrap();
    let push = ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, 1, 0, 0, 4.0, 25.0);
    gpu.run_items(&[Item::Dispatch2(&pipe, &push, n_grp.div_ceil(8), 8, true)], 1).unwrap();
    let got_sa = read_f32(&gpu, &gb4, 8 * n_grp as usize);
    let got_q = read_u32(&gpu, &gb3, 8 * (n_ff / 4));
    for slot in 0..8 {
        let s = scales[ids_data[slot] as usize];
        let mut mid = vec![0.0f32; n_ff];
        for i in 0..n_ff {
            let g = gu[slot * 2 * n_ff + i] * s;
            let u = gu[slot * 2 * n_ff + n_ff + i] * s;
            let sg = 1.0 / (1.0 + (-g).exp());
            mid[i] = 4.0 * (g / 4.0).tanh() * sg * 25.0 * (u / 25.0).tanh();
        }
        let (wq, wsa) = quantize_acts(&mid);
        assert!(got_sa[slot * n_grp as usize..(slot + 1) * n_grp as usize].iter().all(|v| v.is_finite()));
        assert_close(&format!("SITU scale sa slot {slot}"), &got_sa[slot * n_grp as usize..(slot + 1) * n_grp as usize], &wsa, 1e-4);
        for i in 0..n_ff {
            let q = ((got_q[slot * (n_ff / 4) + i / 4] >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
            assert!((q as i32 - wq[i] as i32).abs() <= 1, "SITU scale q slot {slot} i {i}: {q} vs {}", wq[i]);
        }
    }
}

/// Dense NVFP4 multi-row GEMV (`pipe_nvfp4_id_dense_rows`, `M = 1` path with `EXTRA_ROWS = m - 1`)
/// must read the weights once and produce exactly what running M = 1 once per token produces,
/// including a row tail (`rows = 19`) and both widths (m = 2, m = 4).
#[test]
fn gemv_nvfp4_id_dense_extra_rows_matches_m1() {
    let Some(gpu) = try_vk_gpu() else { return };
    for k in [256usize, 1152] {
        for rows in [16usize, 19] {
            let nb64 = k / 64;
            let mut raw = det_bytes(rows * nb64 * 36, 0x9E3779B9);
            for blk in raw.chunks_exact_mut(36) {
                blk[0] &= 0x5F;
                blk[1] = if blk[1] & 3 == 0 { 0x00 } else { (blk[1] & 0x3F) | 0x08 };
                blk[2] = if blk[2] & 7 == 0 { 0x7F } else { blk[2] & 0x4F };
                blk[3] = (blk[3] & 0x3F) | 0x10;
            }
            let (codes, params) = split_streams(Canonical::Nvfp4, &raw);
            let w_scale = [0.7f32];
            let rw = [1.0f32];
            let bc = gpu.alloc(codes.len() as u64).unwrap();
            gpu.write_buf(&bc, &codes).unwrap();
            let bp = gpu.alloc(params.len() as u64).unwrap();
            gpu.write_buf(&bp, &params).unwrap();
            let bid = buf_u32(&gpu, &[0u32]);
            let bws = buf_f32(&gpu, &w_scale);
            let brw = buf_f32(&gpu, &rw);
            let pc = PcNvfp4Id {
                n_rows: rows as u32,
                n_blocks64: nb64 as u32,
                act_stride_u32: (k / 4) as u32,
                sa_stride: (k / 32) as u32,
                apply_rw: 1,
            };
            let xs: Vec<Vec<f32>> = (0..4)
                .map(|t| (0..k).map(|i| ((i as f32) * 0.07 + t as f32 * 0.5).sin()).collect())
                .collect();
            for m in [2usize, 4] {
                let mut q8 = Vec::new();
                let mut sa = Vec::new();
                for x in &xs[..m] {
                    let (q, s) = pack_q8(x);
                    q8.extend_from_slice(&q);
                    sa.extend_from_slice(&s);
                }
                let bq = gpu.alloc((q8.len() * 4) as u64).unwrap();
                gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
                let bs = buf_f32(&gpu, &sa);
                // Reference: one M = 1 GEMV per token.
                let mut want = Vec::new();
                for t in 0..m {
                    let bqt = gpu.alloc((k / 4 * 4) as u64).unwrap();
                    gpu.write_buf(&bqt, bytemuck::cast_slice(&q8[t * (k / 4)..(t + 1) * (k / 4)])).unwrap();
                    let bst = buf_f32(&gpu, &sa[t * (k / 32)..(t + 1) * (k / 32)]);
                    let bo = buf_f32(&gpu, &vec![0.0; rows]);
                    let p1 = pipe_nvfp4_id_m(&gpu, 1, &bc, &bp, &bqt, &bst, &bid, &bws, &brw, &bo).unwrap();
                    gpu.run(&p1, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1).unwrap();
                    want.extend(read_f32(&gpu, &bo, rows));
                }
                for swar in [false, true] {
                    let bo = buf_f32(&gpu, &vec![0.0; m * rows]);
                    let pm = pipe_nvfp4_id_dense_rows(&gpu, m as u32, swar, &bc, &bp, &bq, &bs, &bid, &bws, &brw, &bo).unwrap();
                    gpu.run(&pm, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1).unwrap();
                    let got = read_f32(&gpu, &bo, m * rows);
                    assert!(got.iter().all(|v| v.is_finite()), "non-finite for k={k} rows={rows} m={m} swar={swar}");
                    let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(err <= 1e-6, "dense rows k={k} rows={rows} m={m} swar={swar}: max abs err {err:.3e}");
                }
            }
        }
    }
}
