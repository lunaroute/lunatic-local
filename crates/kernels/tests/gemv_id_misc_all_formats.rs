//! GPU-vs-CPU parity for `gemv_id_misc` across ALL 19 quantized canonical formats
//! (grouped-MoE decode, M = 1, `ids = [2, 0]`, `apply_rw = 1`) at `K = 512` and `K = 2048`.
//!
//! `inkling_ops.rs` only covers 7 formats (Q5_0/IQ4_NL/IQ4_XS/Q4_K/Q5_K/Q8_0/Q6_K) and
//! `qwen35_ops.rs` adds Q3_K/IQ3_S/Q5_K. The IQ1/IQ2/IQ3 grid branches were never checked
//! against `quant::gemv_ref` — this test closes that gap (they need the `tables_u32()`
//! codebook buffer, so `pipe_id_misc_m_tab` must be used, not the 9-arg `pipe_id_misc`).

use kernels::inkling::*;
use quant::{gemv_ref, quantize_acts, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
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
            eprintln!("skipping GPU kernel test: {e}");
            None
        }
    }
}

/// Force every 16-bit half in the buffer to be finite and small so random bytes never
/// produce NaN/Inf scales (both the kernel and `quant::gemv_ref` read the same bytes).
fn sanitize_halves(raw: &mut [u8]) {
    for i in (0..raw.len().saturating_sub(1)).step_by(2) {
        raw[i + 1] = (raw[i + 1] & 0x83) | (6 << 2);
    }
}

#[test]
fn packed_signs_match_every_grid_word() {
    use quant::ggml_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID};
    let iq2 = IQ2S_GRID.iter().chain(&IQ2XS_GRID).chain(&IQ2XXS_GRID);
    for word in iq2.flat_map(|&v| [v as u32, (v >> 32) as u32]).chain(IQ3XXS_GRID) {
        for signs in 0u32..16 {
            let neg = (signs * 0x204081) & 0x01010101;
            let packed = (word ^ (neg * 255)).wrapping_add(neg);
            for (i, magnitude) in word.to_le_bytes().into_iter().enumerate() {
                assert!((1..=127).contains(&magnitude));
                let sign = if signs & (1 << i) == 0 { 1 } else { -1 };
                assert_eq!(packed.to_le_bytes()[i] as i8, sign * magnitude as i8);
            }
        }
    }
}

/// Warm-cache microbenchmark, not end-to-end token throughput. Time a batch of
/// serialized dispatches per submission to amortize the CPU/GPU round trip.
#[test]
#[ignore = "manual Flint M=1 Metal benchmark"]
fn bench_flint_iq_decode() {
    let gpu = Gpu::new().unwrap();
    let tab = buf_u32(&gpu, &kernels::tables_u32());
    let ids = buf_u32(&gpu, &[5, 2, 0, 4, 1, 3]);
    let rw = buf_f32(&gpu, &[0.3; 6]);
    const REPS: usize = 64;
    for (fmt, canon) in [
        (MISC_IQ2_XS, Canonical::Iq2Xs),
        (MISC_IQ2_S, Canonical::Iq2S),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs),
        (MISC_IQ2_XXS, Canonical::Iq2Xxs),
    ] {
        for (rows, k) in [(512usize, 2048usize), (2048, 512)] {
            let down = k == 512;
            let blocks = k / 256;
            let mut raw = det_bytes(6 * rows * blocks * canon.block_bytes() as usize, 42);
            for block in raw.chunks_exact_mut(canon.block_bytes() as usize) {
                block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
            }
            let (codes, params) = split_streams(canon, &raw);
            let upload = |data: &[u8]| {
                let b = gpu.alloc(data.len() as u64).unwrap();
                gpu.write_buf(&b, data).unwrap();
                b
            };
            let bc = upload(&codes);
            let bp = upload(&params);
            let act = upload(&det_bytes(k * 6, 123));
            let sa = buf_f32(&gpu, &vec![0.01; k * 6 / 32]);
            let out = gpu.alloc((6 * rows * 4) as u64).unwrap();
            let pipe = pipe_id_misc_m_tab(&gpu, fmt, 1, &bc, &bp, &act, &sa, &ids, &rw, &out, &tab).unwrap();
            let pc = PcIdMisc {
                n_rows: rows as u32,
                n_blocks: blocks as u32,
                act_stride_u32: if down { k as u32 / 4 } else { 0 },
                sa_stride: if down { k as u32 / 32 } else { 0 },
                apply_rw: down as u32,
            };
            let items: Vec<_> = (0..REPS).map(|_| {
                Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), rows as u32 / 8, 6, true)
            }).collect();
            let cmd = gpu.record_items(&items).unwrap();
            for _ in 0..4 { gpu.submit_recorded(&cmd).unwrap(); }
            let mut samples = [0.0; 21];
            for s in &mut samples { *s = gpu.submit_recorded(&cmd).unwrap() * 1e6 / REPS as f64; }
            samples.sort_by(f64::total_cmp);
            println!("{canon:?} rows={rows} K={k}: {:.2} us/dispatch", samples[10]);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn flint_specialized_decode_matches_cpu() {
    let Some(gpu) = try_vk_gpu() else { return };
    let tab = buf_u32(&gpu, &kernels::tables_u32());
    let rows = 80usize;
    let upload = |data: &[u8]| {
        let b = gpu.alloc(data.len() as u64).unwrap();
        gpu.write_buf(&b, data).unwrap();
        b
    };
    for (canon, k) in [
        (Canonical::Iq2Xxs, 512usize), (Canonical::Iq2Xxs, 2048),
        (Canonical::Q4K, 1024), (Canonical::Q4K, 2048), (Canonical::Q4K, 4096),
    ] {
        let expert = canon == Canonical::Iq2Xxs;
        let down = k == 512;
        let slots = if expert { 6 } else { 1 };
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(slots * rows * nb * bb, 42);
        for block in raw.chunks_exact_mut(bb) {
            sanitize_halves(&mut block[..if expert { 2 } else { 4 }]);
        }
        let (codes, params) = split_streams(canon, &raw);
        let bc = upload(&codes);
        let bp = upload(&params);
        let x: Vec<_> = (0..k * if down { slots } else { 1 })
            .map(|i| (i as f32 * 0.09).sin()).collect();
        let (q, scales) = pack_q8(&x);
        let bq = upload(bytemuck::cast_slice(&q));
        let bs = buf_f32(&gpu, &scales);
        let ids = [5, 2, 4, 0, 1, 3];
        let rw = [0.2, 0.3, 0.1, 0.4, 0.7, 0.9];
        let bid = buf_u32(&gpu, &ids);
        let brw = buf_f32(&gpu, &rw);
        let out = buf_f32(&gpu, &vec![f32::NAN; rows * slots]);
        let (pipe, gx, push) = if expert {
            let pc = PcIdMisc {
                n_rows: rows as u32, n_blocks: nb as u32,
                act_stride_u32: if down { k as u32 / 4 } else { 0 },
                sa_stride: if down { k as u32 / 32 } else { 0 }, apply_rw: down as u32,
            };
            let (p, gx) = kernels::flint::pipe_flint_iq2xxs(
                &gpu, &pc, [&bc, &bp, &bq, &bs, &bid, &brw, &out, &tab],
            ).unwrap();
            (p, gx, bytemuck::bytes_of(&pc).to_vec())
        } else {
            let pc = kernels::PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
            let (p, gx) = kernels::flint::pipe_flint_q4k(&gpu, &pc, [&bc, &bp, &bq, &bs, &out]).unwrap();
            (p, gx, bytemuck::bytes_of(&pc).to_vec())
        };
        gpu.run_items(&[Item::Dispatch2(&pipe, &push, gx, slots as u32, true)], 1).unwrap();
        let got = read_f32(&gpu, &out, rows * slots);
        for slot in 0..slots {
            let eid = if expert { ids[slot] as usize } else { 0 };
            let a = if down { slot * k } else { 0 };
            let want = gemv_ref(canon, codes.chunks_exact(codes.len()/slots).nth(eid).unwrap(),
                params.chunks_exact(params.len()/slots).nth(eid).unwrap(), rows as u64, k as u64, &x[a..a+k]);
            let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            for (r, value) in want.into_iter().enumerate() {
                let expected = if down { value * rw[slot] } else { value };
                assert!((got[slot*rows+r] - expected).abs() < scale * 1e-4, "{canon:?} K={k} slot={slot} row={r}");
            }
        }
    }
}

#[test]
fn gemv_id_misc_all_formats_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let btab = buf_u32(&gpu, &kernels::tables_u32());

    let all = [
        (MISC_Q5_0, Canonical::Q5_0),
        (MISC_IQ4_NL, Canonical::Iq4Nl),
        (MISC_IQ4_XS, Canonical::Iq4Xs),
        (MISC_Q4_K, Canonical::Q4K),
        (MISC_Q5_K, Canonical::Q5K),
        (MISC_Q8_0, Canonical::Q8),
        (MISC_Q6_K, Canonical::Q6K),
        (MISC_Q2_K, Canonical::Q2K),
        (MISC_IQ3_S, Canonical::Iq3S),
        (MISC_Q3_K, Canonical::Q3K),
        (MISC_Q4_0, Canonical::Q4_0),
        (MISC_Q4_1, Canonical::Q4_1),
        (MISC_Q5_1, Canonical::Q5_1),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs),
        (MISC_IQ2_S, Canonical::Iq2S),
        (MISC_IQ2_XS, Canonical::Iq2Xs),
        (MISC_IQ2_XXS, Canonical::Iq2Xxs),
        (MISC_IQ1_S, Canonical::Iq1S),
        (MISC_IQ1_M, Canonical::Iq1M),
        (MISC_MXFP4, Canonical::Mxfp4),
    ];

    let mut failures: Vec<String> = Vec::new();
    for (fmt_id, canon) in all {
        for k in [512usize, 2048usize] {
            let rows = 16usize;
            let n_exp = 3usize;
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0xCAFE + fmt_id as u64 * 17 + k as u64);
            if canon == Canonical::Mxfp4 {
                for block in raw.chunks_exact_mut(bb) {
                    block[0] = 120u8 + (block[0] & 0x07u8);
                }
            } else if matches!(canon, Canonical::Iq2Xs | Canonical::Iq2S | Canonical::Iq2Xxs | Canonical::Iq3Xxs) {
                // Only d is a half. Keep all bits of the random indices and signs.
                for block in raw.chunks_exact_mut(bb) {
                    sanitize_halves(&mut block[..2]);
                }
            } else {
                sanitize_halves(&mut raw);
            }
            let (codes, params) = split_streams(canon, &raw);
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.09).sin()).collect();
            let (q8, sa) = pack_q8(&x);
            let ids = [2u32, 0u32];
            let rw = [2.5f32, 5.5];

            let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
            let mut cpad = codes.clone();
            cpad.resize(codes.len().next_multiple_of(4), 0);
            gpu.write_buf(&bc, &cpad).unwrap();
            let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
            let mut ppad = params.clone();
            ppad.resize(params.len().next_multiple_of(4), 0);
            gpu.write_buf(&bp, &ppad).unwrap();
            let bq = gpu.alloc((q8.len() * 4) as u64).unwrap();
            gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
            let bs = buf_f32(&gpu, &sa);
            let bid = buf_u32(&gpu, &ids);
            let brw = buf_f32(&gpu, &rw);
            let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);

            let pipe = pipe_id_misc_m_tab(&gpu, fmt_id, 1, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
            let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 1 };
            gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 2, true)], 1)
                .unwrap();
            let got = read_f32(&gpu, &bo, 2 * rows);

            let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
            let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;
            for (slot, &eid) in ids.iter().enumerate() {
                let e = eid as usize;
                let mut want = gemv_ref(
                    canon,
                    &codes[e * exp_c..(e + 1) * exp_c],
                    &params[e * exp_p..(e + 1) * exp_p],
                    rows as u64,
                    k as u64,
                    &x,
                );
                for v in &mut want { *v *= rw[slot]; }
                let label = format!("{canon:?} K={k} slot={slot}");
                assert!(got.iter().chain(&want).all(|v| v.is_finite()), "nonfinite {label}");
                let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let worst = got[slot * rows..(slot + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0.0f32, f32::max);
                if worst > 1e-4 {
                    failures.push(format!("{label}: worst rel err {worst:.3e}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!("gemv_id_misc parity failures:\n{}", failures.join("\n"));
    }
}

#[test]
fn gemv_id_misc_two_rows_odd_rows_and_m2_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let btab = buf_u32(&gpu, &kernels::tables_u32());
    let rows = 513usize;
    let n_exp = 3usize;
    for (fmt_id, canon) in [
        (MISC_Q5_0, Canonical::Q5_0),
        (MISC_Q8_0, Canonical::Q8),
        (MISC_Q4_0, Canonical::Q4_0),
    ] {
        for k in [512usize, 2688usize] {
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0xBEEF + fmt_id as u64 * 31 + k as u64);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);

            let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
            let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;

            let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
            let mut cpad = codes.clone();
            cpad.resize(codes.len().next_multiple_of(4), 0);
            gpu.write_buf(&bc, &cpad).unwrap();
            let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
            let mut ppad = params.clone();
            ppad.resize(params.len().next_multiple_of(4), 0);
            gpu.write_buf(&bp, &ppad).unwrap();

            // M=1 check (apply_rw=1, 2 expert slots)
            {
                let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.07).sin()).collect();
                let (q8, sa) = pack_q8(&x);
                let ids = [2u32, 0u32];
                let rw = [1.5f32, 0.75];
                let bq = buf_u32(&gpu, bytemuck::cast_slice(&q8));
                let bs = buf_f32(&gpu, &sa);
                let bid = buf_u32(&gpu, &ids);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![f32::NAN; 2 * rows]);

                let pipe = pipe_id_misc_m_tab_rows(&gpu, fmt_id, 1, true, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 1 };
                gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(16), 2, true)], 1).unwrap();
                let got = read_f32(&gpu, &bo, 2 * rows);
                for (slot, &eid) in ids.iter().enumerate() {
                    let e = eid as usize;
                    let mut want = gemv_ref(canon, &codes[e * exp_c..(e + 1) * exp_c], &params[e * exp_p..(e + 1) * exp_p], rows as u64, k as u64, &x);
                    for v in &mut want { *v *= rw[slot]; }
                    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    let worst = got[slot * rows..(slot + 1) * rows].iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                    assert!(worst < 1e-4, "M=1 two_rows {canon:?} K={k} slot={slot}: worst={worst:.3e}");
                }
            }

            // M=2 deduplicated check (expert 2 shared by slots 0 & 1)
            {
                let x: Vec<f32> = (0..2 * k).map(|i| ((i as f32) * 0.05).cos()).collect();
                let (q0, sa0) = pack_q8(&x[..k]);
                let (q1, sa1) = pack_q8(&x[k..]);
                let mut q_all = Vec::with_capacity(2 * q0.len());
                q_all.extend_from_slice(&q0);
                q_all.extend_from_slice(&q1);
                let mut sa_all = Vec::with_capacity(2 * sa0.len());
                sa_all.extend_from_slice(&sa0);
                sa_all.extend_from_slice(&sa1);
                // M=2 dedup table: ubase=1: [eid=2, cnt=2, sl0=0, sl1=1]
                let dedup = [1u32, 2, 2, 0, 1];
                let rw = [0.6f32, 1.2];
                let bq = buf_u32(&gpu, bytemuck::cast_slice(&q_all));
                let bs = buf_f32(&gpu, &sa_all);
                let bid = buf_u32(&gpu, &dedup);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![f32::NAN; 2 * rows]);

                let pipe = pipe_id_misc_m_tab_rows(&gpu, fmt_id, 2, true, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 1 };
                gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(16), 1, true)], 1).unwrap();
                let got = read_f32(&gpu, &bo, 2 * rows);
                for slot in 0..2usize {
                    let e = 2usize;
                    let mut want = gemv_ref(canon, &codes[e * exp_c..(e + 1) * exp_c], &params[e * exp_p..(e + 1) * exp_p], rows as u64, k as u64, &x[slot * k..(slot + 1) * k]);
                    for v in &mut want { *v *= rw[slot]; }
                    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    let worst = got[slot * rows..(slot + 1) * rows].iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                    assert!(worst < 1e-4, "M=2 two_rows {canon:?} K={k} slot={slot}: worst={worst:.3e}");
                }
            }
        }
    }
}

#[test]
fn gemv_id_misc_four_rows_and_ktiled_sram_match_cpu_ref() {
    use kernels::inkling::pipe_id_misc_m_tab_r;
    let Some(gpu) = try_vk_gpu() else { return };
    let btab = buf_u32(&gpu, &kernels::tables_u32());
    let rows = 515usize; // Odd non-multiple of 4, 8, 16, 32
    let n_exp = 2usize;
    for (fmt_id, canon) in [
        (MISC_IQ4_NL, Canonical::Iq4Nl),
        (MISC_Q4_0, Canonical::Q4_0),
        (MISC_Q4_1, Canonical::Q4_1),
        (MISC_Q5_0, Canonical::Q5_0),
        (MISC_Q8_0, Canonical::Q8),
    ] {
        // K=12544 exercises K-tiled sh_ai8 (n_blocks = 392 > 256) as in Nano-4B ffn_down!
        for k in [2688usize, 12544usize] {
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0xF00D + fmt_id as u64 * 41 + k as u64);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);

            let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
            let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;

            let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
            let mut cpad = codes.clone();
            cpad.resize(codes.len().next_multiple_of(4), 0);
            gpu.write_buf(&bc, &cpad).unwrap();
            let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
            let mut ppad = params.clone();
            ppad.resize(params.len().next_multiple_of(4), 0);
            gpu.write_buf(&bp, &ppad).unwrap();

            // M=1 check (dense single-slot, rows_per_sg=4 -> gx = div_ceil(32))
            {
                let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.037).sin()).collect();
                let (q8, sa) = pack_q8(&x);
                let ids = [1u32];
                let rw = [1.0f32];
                let bq = buf_u32(&gpu, bytemuck::cast_slice(&q8));
                let bs = buf_f32(&gpu, &sa);
                let bid = buf_u32(&gpu, &ids);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![f32::NAN; rows]);

                let pipe = pipe_id_misc_m_tab_r(&gpu, fmt_id, 1, 4, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
                gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(32), 1, true)], 1).unwrap();
                let got = read_f32(&gpu, &bo, rows);
                let want = gemv_ref(canon, &codes[exp_c..2 * exp_c], &params[exp_p..2 * exp_p], rows as u64, k as u64, &x);
                let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                assert!(worst < 1e-4, "M=1 four_rows {canon:?} K={k}: worst={worst:.3e}");
            }

            // M=4 deduplicated check (expert 1 shared across all 4 slots -> exercises multi-M K-tiled SRAM!)
            if k == 2688 {
                let m = 4usize;
                let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.029).cos()).collect();
                let mut q_all = Vec::with_capacity(m * (k / 4));
                let mut sa_all = Vec::with_capacity(m * (k / 32));
                for s in 0..m {
                    let (qs, sas) = pack_q8(&x[s * k..(s + 1) * k]);
                    q_all.extend_from_slice(&qs);
                    sa_all.extend_from_slice(&sas);
                }
                let dedup = [1u32, 1, m as u32, 0, 1, 2, 3];
                let rw = [0.5f32, 0.9, 1.25, 1.5];
                let bq = buf_u32(&gpu, bytemuck::cast_slice(&q_all));
                let bs = buf_f32(&gpu, &sa_all);
                let bid = buf_u32(&gpu, &dedup);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![f32::NAN; m * rows]);

                let pipe = pipe_id_misc_m_tab_r(&gpu, fmt_id, m as u32, 4, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 1 };
                gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(32), 1, true)], 1).unwrap();
                let got = read_f32(&gpu, &bo, m * rows);
                for slot in 0..m {
                    let mut want = gemv_ref(canon, &codes[exp_c..2 * exp_c], &params[exp_p..2 * exp_p], rows as u64, k as u64, &x[slot * k..(slot + 1) * k]);
                    for v in &mut want { *v *= rw[slot]; }
                    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                    let worst = got[slot * rows..(slot + 1) * rows].iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                    assert!(worst < 1e-4, "M=4 four_rows {canon:?} K={k} slot={slot}: worst={worst:.3e}");
                }
            }
        }
    }
}

/// Multi-slot dedup with heterogeneous groups (cnt 1..=M) and `rows_per_sg = 1` (the Linux path):
/// covers the Qwen35/Qwen4 expert gate/up (`apply_rw = 0`: slot -> token via `slot >> 3`) and down
/// (`apply_rw = 1`: activation row = slot) mappings at M = 4 and M = 8.
#[test]
fn gemv_id_misc_multi_slot_dedup_mixed_groups_matches_cpu_ref() {
    use kernels::inkling::PcIdMisc;
    let Some(gpu) = try_vk_gpu() else { return };
    let btab = buf_u32(&gpu, &kernels::tables_u32());
    let rows = 64usize;
    let kb = 8usize; // k_exp: slot = token * kb + route
    for (fmt_id, canon) in [
        (MISC_Q8_0, Canonical::Q8),
        (MISC_IQ4_XS, Canonical::Iq4Xs),
        (MISC_IQ3_S, Canonical::Iq3S),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs),
        (MISC_IQ2_S, Canonical::Iq2S),
        (MISC_Q4_0, Canonical::Q4_0),
        (MISC_Q6_K, Canonical::Q6K),
    ] {
        for m in [2usize, 4, 8] {
            let n_exp = 5usize.max((m * kb).div_ceil(m) + 2);
            for (k, apply_rw) in [(512usize, 0u32), (512, 1), (2048, 0), (2048, 1)] {
                {
                    let be = canon.block_elems() as usize;
                    let bb = canon.block_bytes() as usize;
                    let nb = k / be;
                    let mut raw = det_bytes(n_exp * rows * nb * bb, 0xBEEF + fmt_id as u64 * 31 + m as u64 * 7 + k as u64);
                    sanitize_halves(&mut raw);
                    let (codes, params) = split_streams(canon, &raw);
                    let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
                    let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
                    let exp_c = rows * nb * cpb;
                    let exp_p = rows * nb * ppb;
                    let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
                    let mut cpad = codes.clone();
                    cpad.resize(codes.len().next_multiple_of(4), 0);
                    gpu.write_buf(&bc, &cpad).unwrap();
                    let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
                    let mut ppad = params.clone();
                    ppad.resize(params.len().next_multiple_of(4), 0);
                    gpu.write_buf(&bp, &ppad).unwrap();

                    // Heterogeneous dedup: spread slots over `n_exp` experts with every group cnt <= m.
                    let n_slots = m * kb;
                    let mut cnts = vec![0usize; n_exp];
                    let mut eid_of: Vec<usize> = Vec::with_capacity(n_slots);
                    for _ in 0..n_slots {
                        let g = (0..n_exp)
                            .filter(|&g| cnts[g] < m)
                            .min_by_key(|&g| (cnts[g], g))
                            .expect("expert capacity");
                        cnts[g] += 1;
                        eid_of.push(g);
                    }
                    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
                    for (s, &e) in eid_of.iter().enumerate() {
                        match groups.iter_mut().find(|(ge, _)| *ge == e) {
                            Some((_, v)) => v.push(s),
                            None => groups.push((e, vec![s])),
                        }
                    }
                    assert!(groups.iter().all(|(_, v)| v.len() <= m), "group larger than M");
                    let mut dedup = vec![groups.len() as u32];
                    for (e, slots) in &groups {
                        dedup.push(*e as u32);
                        dedup.push(slots.len() as u32);
                        let mut sl = slots.clone();
                        sl.resize(m, 0);
                        dedup.extend_from_slice(&sl.iter().map(|&s| s as u32).collect::<Vec<_>>());
                    }
                    // Activations: rows = per token when apply_rw = 0, per slot when apply_rw = 1.
                    let n_act = if apply_rw == 0 { m } else { n_slots };
                    let x: Vec<f32> = (0..n_act * k).map(|i| ((i as f32) * 0.031).sin()).collect();
                    let mut q_all = Vec::new();
                    let mut sa_all = Vec::new();
                    for s in 0..n_act {
                        let (qs, sas) = pack_q8(&x[s * k..(s + 1) * k]);
                        q_all.extend_from_slice(&qs);
                        sa_all.extend_from_slice(&sas);
                    }
                    let rw: Vec<f32> = (0..n_slots).map(|s| 0.5 + 0.1 * s as f32).collect();
                    let bq = buf_u32(&gpu, bytemuck::cast_slice(&q_all));
                    let bs = buf_f32(&gpu, &sa_all);
                    let bid = buf_u32(&gpu, &dedup);
                    let brw = buf_f32(&gpu, &rw);
                    let bo = buf_f32(&gpu, &vec![f32::NAN; n_slots * rows]);

                    let pipe = pipe_id_misc_m_tab_rows(&gpu, fmt_id, m as u32, false, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                    let pc = PcIdMisc {
                        n_rows: rows as u32,
                        n_blocks: nb as u32,
                        act_stride_u32: (k / 4) as u32,
                        sa_stride: (k / 32) as u32,
                        apply_rw,
                    };
                    gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 1, true)], 1).unwrap();
                    let got = read_f32(&gpu, &bo, n_slots * rows);
                    let mut worst_all = 0.0f32;
                    for slot in 0..n_slots {
                        let e = eid_of[slot];
                        let act = if apply_rw == 0 { slot >> 3 } else { slot };
                        let mut want = gemv_ref(canon, &codes[e * exp_c..(e + 1) * exp_c], &params[e * exp_p..(e + 1) * exp_p], rows as u64, k as u64, &x[act * k..(act + 1) * k]);
                        if apply_rw != 0 {
                            for v in &mut want { *v *= rw[slot]; }
                        }
                        let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                        let worst = got[slot * rows..(slot + 1) * rows].iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
                        worst_all = worst_all.max(worst);
                        assert!(worst < 1e-4, "mixed dedup {canon:?} m={m} K={k} apply_rw={apply_rw} slot={slot} (eid {e}): worst={worst:.3e}");
                    }
                    let _ = worst_all;
                }
            }
        }
    }
}
