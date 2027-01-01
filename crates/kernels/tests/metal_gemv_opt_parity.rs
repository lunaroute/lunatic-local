#![cfg(target_os = "macos")]
//! Targeted GPU-vs-CPU parity and regression tests for Metal 4 decode/verify GEMV optimizations
//! and bug fixes (`gemv_l4t` odd `n_blocks`, `gemv_kq` Q6_K K=256 half-warp, `gemv_q8` TWO_ROWS
//! & ONE_ROW SLM scoping, and `gemv_id_misc` Q4_K/Q5_K/IQ4_XS/IQ4_NL M=1..8).

use kernels::inkling::*;
use kernels::qwen4::pipe_q8_m_opt_rows;
use kernels::{PcL4t, L4T_SPV};
use quant::{gemv_ref, quantize_acts, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Buf, Gpu, Item};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new failed: {e}");
            }
            eprintln!("skipping Metal parity test: {e}");
            None
        }
    }
}

fn buf_bytes(gpu: &Gpu, data: &[u8]) -> Buf {
    let aligned = data.len().max(4).next_multiple_of(4);
    let b = gpu.alloc(aligned as u64).unwrap();
    let mut padded = data.to_vec();
    padded.resize(aligned, 0);
    gpu.write_buf(&b, &padded).unwrap();
    b
}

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

fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for b in &mut out {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (x >> 32) as u8;
    }
    out
}

fn sanitize_halves(raw: &mut [u8]) {
    for i in (0..raw.len().saturating_sub(1)).step_by(2) {
        raw[i + 1] = (raw[i + 1] & 0x83) | (6 << 2);
    }
}

fn split_streams(c: Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = c.block_bytes() as usize;
    let (mut codes, mut params) = (Vec::new(), Vec::new());
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in segments(c) {
            let s = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES {
                codes.extend_from_slice(s);
            } else {
                params.extend_from_slice(s);
            }
        }
    }
    (codes, params)
}

fn pack_q8_batch(xs: &[Vec<f32>]) -> (Vec<i32>, Vec<f32>) {
    let mut q8_all = Vec::new();
    let mut sa_all = Vec::new();
    for x in xs {
        let (q, sa) = quantize_acts(x);
        let mut words = vec![0u32; x.len() / 4];
        for (i, &v) in q.iter().enumerate() {
            words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
        }
        q8_all.extend(words.into_iter().map(|w| w as i32));
        sa_all.extend(sa);
    }
    (q8_all, sa_all)
}

fn make_acts(m: usize, k: usize, seed_offset: usize) -> Vec<Vec<f32>> {
    (0..m)
        .map(|tok| {
            (0..k)
                .map(|i| (((i + tok * 37 + seed_offset) as f32) * 0.073).sin())
                .collect()
        })
        .collect()
}

fn assert_rel_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    assert!(got.iter().chain(want).all(|v| v.is_finite()), "{label}: non-finite output");
    let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / scale)
        .fold(0.0f32, f32::max);
    assert!(worst <= tol, "{label}: worst rel err {worst:.4e} > tol {tol:.4e}");
}

#[test]
fn gemv_l4t_odd_and_even_nblocks_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let canon = Canonical::Iq4Xs;
    let be = canon.block_elems() as usize; // 256
    let bb = canon.block_bytes() as usize;
    // Includes odd n_blocks (3 -> K=768, 9 -> K=2304) and odd n_rows (65)
    for (rows, nb) in [(65usize, 3usize), (33usize, 9usize), (64usize, 8usize)] {
        let k = nb * be;
        let mut raw = det_bytes(rows * nb * bb, 0x4174_0001 + (rows * 131 + nb) as u64);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let xs = make_acts(1, k, rows + nb);
        let (q8, sa) = pack_q8_batch(&xs);

        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
        let bs = buf_f32(&gpu, &sa);
        let bo = buf_f32(&gpu, &vec![0.0; rows]);

        let pipe = gpu.new_pipe(L4T_SPV, &[&bc, &bp, &bq, &bs, &bo], 8, 256, &[]).unwrap();
        let pc = PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
        gpu.run_items(
            &[Item::Dispatch(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8))],
            1,
        )
        .unwrap();

        let got = read_f32(&gpu, &bo, rows);
        let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[0]);
        assert_rel_close(&got, &want, 1e-4, &format!("gemv_l4t rows={rows} nb={nb}"));
    }
}

#[test]
fn gemv_kq_q6k_halfwarp_and_kquant_batches_match_cpu() {
    let Some(gpu) = try_gpu() else { return };

    // Single-block K=256 Q6_K half-warp path (SPEC_5 = 1, gx = rows.div_ceil(16))
    for &rows in &[17usize, 33usize, 257usize] {
        let canon = Canonical::Q6K;
        let k = 256usize;
        let nb = 1usize;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0x6625_0000 + rows as u64);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);

        for &m in &[1usize, 2usize, 4usize, 8usize] {
            let xs = make_acts(m, k, rows * m);
            let (q8, sa) = pack_q8_batch(&xs);
            let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
            let bs = buf_f32(&gpu, &sa);
            let bo = buf_f32(&gpu, &vec![0.0; m * rows]);

            let pipe = pipe_kq_contig_m_spec(&gpu, canon, m as u32, 1, &bc, &bp, &bq, &bs, &bo).unwrap();
            let pc = PcL4t { n_rows: rows as u32, n_blocks: 1 };
            gpu.run_items(
                &[Item::Dispatch(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(16))],
                1,
            )
            .unwrap();

            let got = read_f32(&gpu, &bo, m * rows);
            for tok in 0..m {
                let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[tok]);
                assert_rel_close(
                    &got[tok * rows..(tok + 1) * rows],
                    &want,
                    1e-4,
                    &format!("gemv_kq Q6K nb=1 M={m} rows={rows} tok={tok}"),
                );
            }
        }
    }

    // Standard multi-block Q4_K and Q5_K at M=1, 4, 8
    for canon in [Canonical::Q4K, Canonical::Q5K] {
        let rows = 37usize;
        let k = 1024usize;
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0x4500 + bb as u64);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);

        for &m in &[1usize, 3usize, 4usize, 8usize] {
            let xs = make_acts(m, k, m * 17);
            let (q8, sa) = pack_q8_batch(&xs);
            let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
            let bs = buf_f32(&gpu, &sa);
            let bo = buf_f32(&gpu, &vec![0.0; m * rows]);

            let pipe = pipe_kq_contig_m(&gpu, canon, m as u32, &bc, &bp, &bq, &bs, &bo).unwrap();
            let pc = PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
            gpu.run_items(
                &[Item::Dispatch(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8))],
                1,
            )
            .unwrap();

            let got = read_f32(&gpu, &bo, m * rows);
            for tok in 0..m {
                let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[tok]);
                assert_rel_close(
                    &got[tok * rows..(tok + 1) * rows],
                    &want,
                    1e-4,
                    &format!("gemv_kq {canon:?} M={m} tok={tok}"),
                );
            }
        }
    }
}

#[test]
fn gemv_q8_one_row_and_two_rows_parity_and_bit_exactness() {
    let Some(gpu) = try_gpu() else { return };
    let canon = Canonical::Q8;
    let bb = canon.block_bytes() as usize;

    // Cover K=256, 2048, 4096, and 8448 (nb=264 > MAX_SH_BLKS=256 at M=1!) plus odd n_rows
    for (rows, k) in [(17usize, 256usize), (65usize, 2048usize), (257usize, 4096usize), (33usize, 8448usize)] {
        let nb = k / 32;
        let mut raw = det_bytes(rows * nb * bb, 0x9800_0000 + (rows * 7 + nb) as u64);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);

        for &m in &[1usize, 2usize, 4usize, 8usize] {
            let xs = make_acts(m, k, m + rows);
            let (q8, sa) = pack_q8_batch(&xs);
            let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
            let bs = buf_f32(&gpu, &sa);

            // ONE_ROW = 0, TWO_ROWS = 0 vs ONE_ROW = 0, TWO_ROWS = 1 vs ONE_ROW = 1
            let bo_single = buf_f32(&gpu, &vec![0.0; m * rows]);
            let bo_two = buf_f32(&gpu, &vec![0.0; m * rows]);
            let bo_one = buf_f32(&gpu, &vec![0.0; m * rows]);

            let p_single = pipe_q8_m_opt_rows(&gpu, m as u32, false, false, &bc, &bp, &bq, &bs, &bo_single).unwrap();
            let p_two = pipe_q8_m_opt_rows(&gpu, m as u32, false, true, &bc, &bp, &bq, &bs, &bo_two).unwrap();
            let p_one = pipe_q8_m_opt_rows(&gpu, m as u32, true, false, &bc, &bp, &bq, &bs, &bo_one).unwrap();
            let pc = PcQ8 { n_rows: rows as u32, n_blocks: nb as u32, mode: 0 };

            gpu.run_items(
                &[
                    Item::Dispatch(&p_single, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8)),
                    Item::Dispatch(&p_two, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(16)),
                    Item::Dispatch(&p_one, bytemuck::bytes_of(&pc), rows as u32),
                ],
                1,
            )
            .unwrap();

            let got_single = read_f32(&gpu, &bo_single, m * rows);
            let got_two = read_f32(&gpu, &bo_two, m * rows);
            let got_one = read_f32(&gpu, &bo_one, m * rows);

            // TWO_ROWS=0 and TWO_ROWS=1 must produce bit-identical per-row reduction results
            for (idx, (a, b)) in got_single.iter().zip(&got_two).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "TWO_ROWS bit mismatch at idx={idx} (M={m}, rows={rows}, K={k}): {a} vs {b}"
                );
            }

            for tok in 0..m {
                let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[tok]);
                assert_rel_close(
                    &got_single[tok * rows..(tok + 1) * rows],
                    &want,
                    5e-4,
                    &format!("gemv_q8 single M={m} rows={rows} K={k} tok={tok}"),
                );
                assert_rel_close(
                    &got_one[tok * rows..(tok + 1) * rows],
                    &want,
                    5e-4,
                    &format!("gemv_q8 one_row M={m} rows={rows} K={k} tok={tok}"),
                );
            }
        }
    }
}

#[test]
fn gemv_id_misc_opt_formats_dedup_batches_match_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let cases = [
        (MISC_IQ4_NL, Canonical::Iq4Nl),
        (MISC_IQ4_XS, Canonical::Iq4Xs),
        (MISC_Q4_K, Canonical::Q4K),
        (MISC_Q5_K, Canonical::Q5K),
    ];
    let rows = 33usize;
    let n_exp = 3usize;

    for (fmt_id, canon) in cases {
        for &k in &[512usize, 2048usize] {
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0x1D40 + (fmt_id as u64) * 97 + k as u64);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);
            let bc = buf_bytes(&gpu, &codes);
            let bp = buf_bytes(&gpu, &params);

            let cpb: usize = segments(canon)
                .iter()
                .filter(|(s, _, _)| *s == STREAM_CODES)
                .map(|(_, _, l)| *l as usize)
                .sum();
            let ppb: usize = segments(canon)
                .iter()
                .filter(|(s, _, _)| *s == STREAM_PARAMS)
                .map(|(_, _, l)| *l as usize)
                .sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;

            for &m in &[1usize, 3usize, 4usize, 8usize] {
                let xs = make_acts(m, k, fmt_id as usize + m * 11);
                let (q8, sa) = pack_q8_batch(&xs);
                let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
                let bs = buf_f32(&gpu, &sa);

                let (ids, expected_eids): (Vec<u32>, Vec<usize>) = match m {
                    1 => (vec![2u32], vec![2]),
                    3 => (
                        vec![
                            2,
                            1, 2, 0, 2, 0, // unique 0: eid=1, slots [0,2]
                            0, 1, 1, 0, 0, // unique 1: eid=0, slot [1]
                        ],
                        vec![1, 0, 1],
                    ),
                    4 => (
                        vec![
                            2,
                            1, 3, 0, 1, 3, 0, // unique 0: eid=1, slots [0,1,3] (use_sh_multi / K-tiled)
                            2, 1, 2, 0, 0, 0, // unique 1: eid=2, slot [2]
                        ],
                        vec![1, 1, 2, 1],
                    ),
                    8 => (
                        vec![
                            1,
                            0, 8, 0, 1, 2, 3, 4, 5, 6, 7, // unique 0: all 8 slots share eid=0 (hits K-tiled + use_sh_i8)
                        ],
                        vec![0; 8],
                    ),
                    _ => unreachable!(),
                };
                let n_unique = if m == 1 { 1 } else { ids[0] };
                let rw: Vec<f32> = (0..m).map(|i| 0.5 + (i as f32) * 0.25).collect();
                let bid = buf_u32(&gpu, &ids);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![0.0; m * rows]);

                let pipe = pipe_id_misc_m(&gpu, fmt_id, m as u32, &bc, &bp, &bq, &bs, &bid, &brw, &bo).unwrap();
                let pc = PcIdMisc {
                    n_rows: rows as u32,
                    n_blocks: nb as u32,
                    act_stride_u32: (k / 4) as u32,
                    sa_stride: (k / 32) as u32,
                    apply_rw: 1,
                };
                gpu.run_items(
                    &[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), n_unique, true)],
                    1,
                )
                .unwrap();

                let got = read_f32(&gpu, &bo, m * rows);
                for slot in 0..m {
                    let e = expected_eids[slot];
                    let mut want = gemv_ref(
                        canon,
                        &codes[e * exp_c..(e + 1) * exp_c],
                        &params[e * exp_p..(e + 1) * exp_p],
                        rows as u64,
                        k as u64,
                        &xs[slot],
                    );
                    for v in &mut want {
                        *v *= rw[slot];
                    }
                    assert_rel_close(
                        &got[slot * rows..(slot + 1) * rows],
                        &want,
                        1e-4,
                        &format!("gemv_id_misc {canon:?} K={k} M={m} slot={slot}"),
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn gemv_kq_two_rows_parity() {
    use kernels::inkling::pipe_kq_contig_m_spec_rows;

    let Some(gpu) = try_gpu() else { return };

    // gemv_kq Q4_K / Q5_K / Q6_K TWO_ROWS + inline sh_sum (odd rows=513, K=7680, M=1 & M=2)
    for canon in [Canonical::Q4K, Canonical::Q5K, Canonical::Q6K] {
        let rows = 513usize;
        let k = 7680usize;
        let nb = k / 256;
        let bb = canon.block_bytes() as usize;
        let mut raw = det_bytes(rows * nb * bb, 0x8888 + (canon as u64) * 31);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        for &m in &[1usize, 2usize] {
            let xs = make_acts(m, k, m + 99);
            let (q8, sa) = pack_q8_batch(&xs);
            let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
            let bs = buf_f32(&gpu, &sa);
            let bo1 = buf_f32(&gpu, &vec![0.0; m * rows]);
            let bo2 = buf_f32(&gpu, &vec![0.0; m * rows]);

            let p1 = pipe_kq_contig_m_spec_rows(&gpu, canon, m as u32, 0, false, &bc, &bp, &bq, &bs, &bo1).unwrap();
            let p2 = pipe_kq_contig_m_spec_rows(&gpu, canon, m as u32, 0, true, &bc, &bp, &bq, &bs, &bo2).unwrap();
            let pc = PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
            gpu.run_items(
                &[
                    Item::Dispatch(&p1, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8)),
                    Item::Dispatch(&p2, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(16)),
                ],
                1,
            )
            .unwrap();
            let g1 = read_f32(&gpu, &bo1, m * rows);
            let g2 = read_f32(&gpu, &bo2, m * rows);
            for (i, (a, b)) in g1.iter().zip(&g2).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "KQ TWO_ROWS bit mismatch idx={i} {canon:?} M={m}: {a} vs {b}");
            }
            for tok in 0..m {
                let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[tok]);
                assert_rel_close(&g2[tok * rows..(tok + 1) * rows], &want, 1e-4, &format!("gemv_kq TWO_ROWS {canon:?} M={m} tok={tok}"));
            }
        }
    }

    // pipe_q4_mm_q8 X_F16=2 (Q8_0+sa) + OUT_MODE=3 fused per-WG greedy argmax + (32,8)/(64,8) parity
    {
        use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE};
        use kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_q8, PcQ4Mm};

        for canon in [Canonical::Q4K, Canonical::Q5K, Canonical::Q6K, Canonical::Iq4Xs] {
            let rows = 1029usize; // odd non-multiple of 32/64 to exercise boundary masking!
            let k = 2048usize;
            let nb = k / 256;
            let bb = canon.block_bytes() as usize;
            let mut raw = det_bytes(rows * nb * bb, 0xA55A + (canon as u64) * 53);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);
            let bc = buf_bytes(&gpu, &codes);
            let bp = buf_bytes(&gpu, if params.is_empty() { &[0u8; 4] } else { &params });
            let btab = buf_bytes(&gpu, bytemuck::cast_slice(&kernels::tables_u32()));
            let bdummy = buf_bytes(&gpu, &[0u8; 16]);

            for &m in &[4usize, 8usize] {
                for &bm in &[32u32, 64u32] {
                    let xs = make_acts(m, k, m * 17 + bm as usize);
                    let (q8, sa) = pack_q8_batch(&xs);
                    let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
                    let bs = buf_f32(&gpu, &sa);

                    let bo_full = buf_f32(&gpu, &vec![0.0; m * rows]);
                    let p_full = pipe_q4_mm_q8(
                        &gpu,
                        canonical_mm_fmt(canon),
                        0,
                        bm,
                        8,
                        &bc,
                        &bp,
                        &bq,
                        &bo_full,
                        &btab,
                        &bs,
                    )
                    .unwrap();
                    let n_tgs = (rows as u32).div_ceil(bm);
                    let pc = PcQ4Mm { m: rows as u32, n: m as u32, k: k as u32, split_k: 1, hc: 1 };
                    let bo_part = buf_f32(&gpu, &vec![0.0; m * (n_tgs as usize) * 2]);
                    let bo_arg = buf_bytes(&gpu, &vec![0u8; m * 4]);
                    let p_am = pipe_q4_mm_q8(
                        &gpu,
                        canonical_mm_fmt(canon),
                        3,
                        bm,
                        8,
                        &bc,
                        &bp,
                        &bq,
                        &bo_part,
                        &btab,
                        &bs,
                    )
                    .unwrap();
                    let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &bo_part, &bdummy, &bdummy, &bo_part, &bo_arg, &bdummy).unwrap();
                    let push_red = ink_op_push(OP_ARGMAX_REDUCE, n_tgs, (m as u32) * n_tgs, 0, 0, 0, 0.0, 0.0);

                    gpu.run_items(
                        &[
                            Item::Dispatch2(&p_full, bytemuck::bytes_of(&pc), n_tgs, 1, false),
                            Item::Dispatch2(&p_am, bytemuck::bytes_of(&pc), n_tgs, 1, false),
                            Item::Dispatch2(&p_red, &push_red, 1, m as u32, true),
                        ],
                        1,
                    )
                    .unwrap();

                    let full = read_f32(&gpu, &bo_full, m * rows);
                    let mut got_arg = vec![0u32; m];
                    gpu.read_buf(&bo_arg, bytemuck::cast_slice_mut(&mut got_arg)).unwrap();

                    for tok in 0..m {
                        let slice = &full[tok * rows..(tok + 1) * rows];
                        let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[tok]);
                        assert_rel_close(slice, &want, 2.5e-2, &format!("pipe_q4_mm_q8 {canon:?} bm={bm} M={m} tok={tok}"));
                        let mut exp_idx = 0usize;
                        let mut exp_val = f32::NEG_INFINITY;
                        for (ri, &v) in slice.iter().enumerate() {
                            if v > exp_val {
                                exp_val = v;
                                exp_idx = ri;
                            }
                        }
                        assert_eq!(
                            got_arg[tok] as usize,
                            exp_idx,
                            "OUT_MODE=3 fused argmax mismatch {canon:?} bm={bm} M={m} tok={tok}: got {} vs {}",
                            got_arg[tok],
                            exp_idx
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn qwen4_phase2_fused_hc_indirect_moe_and_two_row_parity() {
    use kernels::inkling::pipe_id_misc_m_tab_rows;
    use kernels::qwen4::*;
    let Some(gpu) = try_gpu() else { return };

    // 1. gemv_id_misc TWO_ROWS + K=512 100%-SIMD parity across IQ4_NL, IQ3_S, IQ3_XXS, Q2_K, Q3_K, MXFP4
    let btab = buf_bytes(&gpu, bytemuck::cast_slice(&kernels::tables_u32()));
    let formats = [
        (MISC_IQ4_NL, Canonical::Iq4Nl, true),
        (MISC_IQ3_S, Canonical::Iq3S, true),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs, true),
        (MISC_Q2_K, Canonical::Q2K, true),
        (MISC_Q3_K, Canonical::Q3K, true),
        (MISC_MXFP4, Canonical::Mxfp4, false),
    ];
    let rows = 33usize;
    let n_exp = 3usize;
    for (fmt_id, canon, two_rows) in formats {
        for &k in &[512usize, 2048usize] {
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0x2F00 + (fmt_id as u64) * 131 + k as u64);
            sanitize_halves(&mut raw);
            if canon == Canonical::Mxfp4 {
                for b in 0..(n_exp * rows * nb) {
                    raw[b * bb] = 118 + (raw[b * bb] % 16);
                }
            }
            let (codes, params) = split_streams(canon, &raw);
            let bc = buf_bytes(&gpu, &codes);
            let bp = buf_bytes(&gpu, if params.is_empty() { &[0u8; 4] } else { &params });
            let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
            let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;
            for &m in &[1usize, 4usize, 8usize] {
                let xs = make_acts(m, k, fmt_id as usize + m * 19 + k);
                let (q8, sa) = pack_q8_batch(&xs);
                let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
                let bs = buf_f32(&gpu, &sa);
                let (ids, expected_eids): (Vec<u32>, Vec<usize>) = match m {
                    1 => (vec![2u32], vec![2]),
                    4 => (vec![2, 1, 3, 0, 1, 3, 0, 2, 1, 2, 0, 0, 0], vec![1, 1, 2, 1]),
                    8 => (vec![2, 0, 5, 0, 1, 2, 4, 7, 0, 0, 0, 2, 3, 3, 5, 6, 0, 0, 0, 0, 0], vec![0, 0, 0, 2, 0, 2, 2, 0]),
                    _ => unreachable!(),
                };
                let n_unique = if m == 1 { 1 } else { ids[0] };
                let rw: Vec<f32> = (0..m).map(|i| 0.4 + (i as f32) * 0.15).collect();
                let bid = buf_u32(&gpu, &ids);
                let brw = buf_f32(&gpu, &rw);
                let bo = buf_f32(&gpu, &vec![0.0; m * rows]);
                let p = pipe_id_misc_m_tab_rows(&gpu, fmt_id, m as u32, two_rows, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
                let pc = PcIdMisc {
                    n_rows: rows as u32,
                    n_blocks: nb as u32,
                    act_stride_u32: (k / 4) as u32,
                    sa_stride: (k / 32) as u32,
                    apply_rw: 1,
                };
                let gx = (rows as u32).div_ceil(if two_rows { 16 } else { 8 });
                gpu.run_items(&[Item::Dispatch2(&p, bytemuck::bytes_of(&pc), gx, n_unique, true)], 1).unwrap();
                let got = read_f32(&gpu, &bo, m * rows);
                for (tok, &eid) in expected_eids.iter().enumerate() {
                    let c_slice = &codes[eid * exp_c..(eid + 1) * exp_c];
                    let p_slice = if exp_p > 0 { &params[eid * exp_p..(eid + 1) * exp_p] } else { &[][..] };
                    let mut want = gemv_ref(canon, c_slice, p_slice, rows as u64, k as u64, &xs[tok]);
                    for v in &mut want {
                        *v *= rw[tok];
                    }
                    assert_rel_close(&got[tok * rows..(tok + 1) * rows], &want, 3.0e-2, &format!("phase2 two_rows {canon:?} K={k} M={m} tok={tok}"));
                }
            }
        }
    }

    // 2. Q4_OP_MOE_COMBINE_NORM_Q vs unfused Q4_OP_MOE_SHEXP_COMBINE + Q4_OP_HC_NORM_Q
    let bdummy = buf_bytes(&gpu, &[0u8; 16]);
    for &n in &[512usize, 2048usize] {
        for &m in &[1usize, 4usize, 8usize] {
            let hc = 4usize;
            let k_exp = 8usize;
            let eps = 1e-6f32;
            let mut rng = 0x55AA_1234u64 + (n as u64) * 7 + (m as u64);
            let mut mk = |len: usize, sc: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        (((rng >> 40) as i32 - (1 << 23)) as f32) / (1u32 << 23) as f32 * sc
                    })
                    .collect()
            };
            let exp_down = mk(m * k_exp * n, 0.25);
            let sh_down = mk(m * n, 0.3);
            let cur = mk(m * n, 0.4);
            let sh_gate_w = mk(n, 0.15);
            let inject_w = mk(m * hc, 0.8);
            let res_init = mk(m * hc * n, 0.6);
            let next_norm_w = mk(hc * n, 0.2).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();

            let b_ed = buf_f32(&gpu, &exp_down);
            let b_sd = buf_f32(&gpu, &sh_down);
            let b_cur = buf_f32(&gpu, &cur);
            let b_sgw = buf_f32(&gpu, &sh_gate_w);
            let b_iw = buf_f32(&gpu, &inject_w);
            let b_nw = buf_f32(&gpu, &next_norm_w);

            // Reference: unfused combine + hc_norm_q
            let b_res_ref = buf_f32(&gpu, &res_init);
            let b_xn_ref = buf_f32(&gpu, &vec![0.0; m * hc * n]);
            let b_q8_ref = buf_bytes(&gpu, &vec![0u8; m * hc * n]);
            let b_sa_ref = buf_f32(&gpu, &vec![0.0; m * hc * (n / 32)]);
            let p_c = pipe_q4_op(&gpu, Q4_OP_MOE_SHEXP_COMBINE, m as u32, &b_ed, &b_sd, &b_cur, &b_sgw, &b_iw, &b_res_ref).unwrap();
            let p_n = pipe_q4_op(&gpu, Q4_OP_HC_NORM_Q, m as u32, &b_res_ref, &b_nw, &b_xn_ref, &b_q8_ref, &b_sa_ref, &bdummy).unwrap();
            let push_c = q4_op_push(Q4_OP_MOE_SHEXP_COMBINE, n as u32, k_exp as u32, hc as u32, 0, 0, 0.0, 0.0);
            let push_n = q4_op_push(Q4_OP_HC_NORM_Q, n as u32, hc as u32, 0, 0, 0, eps, 0.0);
            gpu.run_items(
                &[
                    Item::Dispatch2(&p_c, &push_c, 1, m as u32, false),
                    Item::Dispatch2(&p_n, &push_n, hc as u32, m as u32, true),
                ],
                1,
            )
            .unwrap();

            // Fused: Q4_OP_MOE_COMBINE_NORM_Q
            let b_res_fus = buf_f32(&gpu, &res_init);
            let b_xn_fus = buf_f32(&gpu, &vec![0.0; m * hc * n]);
            let b_q8_fus = buf_bytes(&gpu, &vec![0u8; m * hc * n]);
            let b_sa_fus = buf_f32(&gpu, &vec![0.0; m * hc * (n / 32)]);
            let p_f = pipe_q4_op10(&gpu, Q4_OP_MOE_COMBINE_NORM_Q, m as u32, &b_ed, &b_sd, &b_cur, &b_sgw, &b_iw, &b_res_fus, &b_nw, &b_xn_fus, &b_q8_fus, &b_sa_fus).unwrap();
            let push_f = q4_op_push(Q4_OP_MOE_COMBINE_NORM_Q, n as u32, k_exp as u32, hc as u32, 0, 0, eps, 0.0);
            gpu.run_items(&[Item::Dispatch2(&p_f, &push_f, hc as u32, m as u32, false)], 1).unwrap();

            assert_rel_close(&read_f32(&gpu, &b_res_fus, m * hc * n), &read_f32(&gpu, &b_res_ref, m * hc * n), 1e-5, &format!("MOE_COMBINE_NORM_Q res n={n} M={m}"));
            assert_rel_close(&read_f32(&gpu, &b_xn_fus, m * hc * n), &read_f32(&gpu, &b_xn_ref, m * hc * n), 1e-5, &format!("MOE_COMBINE_NORM_Q xn n={n} M={m}"));
            assert_rel_close(&read_f32(&gpu, &b_sa_fus, m * hc * (n / 32)), &read_f32(&gpu, &b_sa_ref, m * hc * (n / 32)), 1e-5, &format!("MOE_COMBINE_NORM_Q sa n={n} M={m}"));
        }
    }

    // 3. Q4_OP_HC_UP_GATE_MIX_Q vs unfused Q4_OP_GEMV_BF16 + Q4_OP_HC_GATE_MIX_Q (BF16 & F16)
    for is_f16 in [false, true] {
        let n = 2048usize;
        let hc = 4usize;
        let hc_lr = 256usize;
        let inv_hc = 0.25f32;
        let mut raw_w = det_bytes(hc * n * hc_lr * 2, 0x7711 + is_f16 as u64);
        sanitize_halves(&mut raw_w);
        let bw = buf_bytes(&gpu, &raw_w);
        for &m in &[1usize, 4usize, 8usize] {
            let lo = make_acts(m, hc_lr, 13 + m).into_iter().flatten().collect::<Vec<_>>();
            let xn = make_acts(m, hc * n, 29 + m).into_iter().flatten().collect::<Vec<_>>();
            let b_lo = buf_f32(&gpu, &lo);
            let b_xn = buf_f32(&gpu, &xn);

            let b_gate = buf_f32(&gpu, &vec![0.0; m * hc * n]);
            let b_cur_ref = buf_f32(&gpu, &vec![0.0; m * n]);
            let b_q8_ref = buf_bytes(&gpu, &vec![0u8; m * n]);
            let b_sa_ref = buf_f32(&gpu, &vec![0.0; m * (n / 32)]);
            let p_up = pipe_q4_op(&gpu, Q4_OP_GEMV_BF16, m as u32, &bw, &b_lo, &b_gate, &bdummy, &bdummy, &bdummy).unwrap();
            let p_gm = pipe_q4_op(&gpu, Q4_OP_HC_GATE_MIX_Q, m as u32, &b_xn, &b_gate, &b_cur_ref, &b_q8_ref, &b_sa_ref, &bdummy).unwrap();
            let push_up = q4_op_push(Q4_OP_GEMV_BF16, (hc * n) as u32, hc_lr as u32, 0, is_f16 as u32, 0, 0.0, 0.0);
            let push_gm = q4_op_push(Q4_OP_HC_GATE_MIX_Q, n as u32, hc as u32, 0, 0, 0, inv_hc, 0.0);
            gpu.run_items(
                &[
                    Item::Dispatch2(&p_up, &push_up, ((hc * n) as u32).div_ceil(8), 1, false),
                    Item::Dispatch2(&p_gm, &push_gm, (n as u32).div_ceil(256), m as u32, true),
                ],
                1,
            )
            .unwrap();

            let b_cur_fus = buf_f32(&gpu, &vec![0.0; m * n]);
            let b_q8_fus = buf_bytes(&gpu, &vec![0u8; m * n]);
            let b_sa_fus = buf_f32(&gpu, &vec![0.0; m * (n / 32)]);
            let p_ugm = pipe_q4_op(&gpu, Q4_OP_HC_UP_GATE_MIX_Q, m as u32, &bw, &b_lo, &b_cur_fus, &b_q8_fus, &b_sa_fus, &b_xn).unwrap();
            let push_ugm = q4_op_push(Q4_OP_HC_UP_GATE_MIX_Q, n as u32, is_f16 as u32, 0, 0, 0, inv_hc, 0.0);
            gpu.run_items(&[Item::Dispatch2(&p_ugm, &push_ugm, (n / 32) as u32, 1, false)], 1).unwrap();

            assert_rel_close(&read_f32(&gpu, &b_cur_fus, m * n), &read_f32(&gpu, &b_cur_ref, m * n), 1e-5, &format!("HC_UP_GATE_MIX_Q cur f16={is_f16} M={m}"));
            assert_rel_close(&read_f32(&gpu, &b_sa_fus, m * (n / 32)), &read_f32(&gpu, &b_sa_ref, m * (n / 32)), 1e-5, &format!("HC_UP_GATE_MIX_Q sa f16={is_f16} M={m}"));
        }
    }

    // 4. Q4_OP_ROUTER_TOP8 indirect grid emission + Item::DispatchIndirect vs static Item::Dispatch2
    {
        let m = 8usize;
        let n_exp = 256usize;
        let k_exp = 8usize;
        let rows_m = 64usize;
        let k = 512usize;
        let canon = Canonical::Q4K;
        let nb = k / 256;
        let mut raw = det_bytes(n_exp * rows_m * nb * (canon.block_bytes() as usize), 0xBEEF);
        sanitize_halves(&mut raw);
        let (codes, params) = split_streams(canon, &raw);
        let bc = buf_bytes(&gpu, &codes);
        let bp = buf_bytes(&gpu, &params);
        let xs = make_acts(m, k, 91);
        let (q8, sa) = pack_q8_batch(&xs);
        let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
        let bs = buf_f32(&gpu, &sa);

        // Router logits: make some experts collide across tokens so uniq < m * k_exp = 64
        let mut rlog = vec![-10.0f32; m * n_exp];
        for tok in 0..m {
            for r in 0..k_exp {
                let eid = (tok * 3 + r * 7) % 32;
                rlog[tok * n_exp + eid] = 5.0 - (r as f32) * 0.2 + (tok as f32) * 0.01;
            }
        }
        let b_rlog = buf_f32(&gpu, &rlog);
        let b_ind = buf_u32(&gpu, &[0u32; 8]);
        let b_eids = buf_u32(&gpu, &vec![0u32; m * k_exp]);
        let b_erw = buf_f32(&gpu, &vec![0.0; m * k_exp]);
        let b_dedup = buf_u32(&gpu, &vec![0u32; 1 + m * k_exp * (2 + m)]);
        let b_out_stat = buf_f32(&gpu, &vec![0.0; m * k_exp * rows_m]);
        let b_out_ind = buf_f32(&gpu, &vec![0.0; m * k_exp * rows_m]);

        let gx_gu = (rows_m as u32).div_ceil(16);
        let gx_dn = 7u32;
        let p_top = pipe_q4_op(&gpu, Q4_OP_ROUTER_TOP8, m as u32, &b_rlog, &bdummy, &b_ind, &b_eids, &b_erw, &b_dedup).unwrap();
        let push_top = q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, 1u32 | (gx_gu << 8) | (gx_dn << 20), 0, 4, 1.0, 0.0);
        let p_stat = pipe_id_misc_m_tab_rows(&gpu, MISC_Q4_K, m as u32, true, &bc, &bp, &bq, &bs, &b_dedup, &b_erw, &b_out_stat, &btab).unwrap();
        let p_ind = pipe_id_misc_m_tab_rows(&gpu, MISC_Q4_K, m as u32, true, &bc, &bp, &bq, &bs, &b_dedup, &b_erw, &b_out_ind, &btab).unwrap();
        let pc_m = PcIdMisc { n_rows: rows_m as u32, n_blocks: nb as u32, act_stride_u32: (k / 4) as u32, sa_stride: (k / 32) as u32, apply_rw: 0 };

        let rec = gpu
            .record_items(&[
                Item::Dispatch2(&p_top, &push_top, 1, 1, false),
                Item::Dispatch2(&p_stat, bytemuck::bytes_of(&pc_m), gx_gu, (m * k_exp) as u32, true),
                Item::DispatchIndirect(&p_ind, bytemuck::bytes_of(&pc_m), &b_ind, 0, true),
            ])
            .unwrap();
        gpu.submit_recorded(&rec).unwrap();

        let mut ind_words = [0u32; 8];
        gpu.read_buf(&b_ind, bytemuck::cast_slice_mut(&mut ind_words)).unwrap();
        let mut uniq_w = [0u32; 1];
        gpu.read_buf(&b_dedup, bytemuck::cast_slice_mut(&mut uniq_w)).unwrap();
        assert!(uniq_w[0] > 0 && uniq_w[0] < (m * k_exp) as u32, "expected deduplicated uniq < 64, got {}", uniq_w[0]);
        assert_eq!(&ind_words[0..3], &[gx_gu, uniq_w[0], 1]);
        assert_eq!(&ind_words[4..7], &[gx_dn, uniq_w[0], 1]);

        let o_stat = read_f32(&gpu, &b_out_stat, m * k_exp * rows_m);
        let o_ind = read_f32(&gpu, &b_out_ind, m * k_exp * rows_m);
        assert_eq!(o_stat, o_ind, "DispatchIndirect MoE output must be bit-identical to static Dispatch2!");
    }
}

#[test]
fn gemv_kq_fast_path_bit_parity() {
    let Some(gpu) = try_gpu() else { return };
    for (canon, fmt, cb, pb, kq_two) in [
        (Canonical::Q4K, 5u32, 128u32, 16u32, true),
        (Canonical::Q5K, 6u32, 160u32, 16u32, true),
    ] {
        for &(rows, k, spec5) in &[(513usize, 2560usize, 10u32), (257usize, 9216usize, 0u32)] {
            let nb = k / 256;
            let bb = canon.block_bytes() as usize;
            let mut raw = det_bytes(rows * nb * bb, 0x5151 + (canon as u64) * 13 + k as u64);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);
            let bc = buf_bytes(&gpu, &codes);
            let bp = buf_bytes(&gpu, &params);
            let xs = make_acts(1, k, 37);
            let (q8, sa) = pack_q8_batch(&xs);
            let bq = buf_bytes(&gpu, bytemuck::cast_slice(&q8));
            let bs = buf_f32(&gpu, &sa);
            let bo_s = buf_f32(&gpu, &vec![0.0; rows]);
            let bo_f = buf_f32(&gpu, &vec![0.0; rows]);
            let specs = |fast: u32| {
                [(0, fmt), (1, cb), (2, pb), (5, spec5), (6, kq_two as u32), (7, fast)]
            };
            let ps = gpu
                .new_pipe(kernels::KQ_SPV, &[&bc, &bp, &bq, &bs, &bo_s], 8, 256, &specs(0))
                .unwrap();
            let pf = gpu
                .new_pipe(kernels::KQ_SPV, &[&bc, &bp, &bq, &bs, &bo_f], 8, 256, &specs(1))
                .unwrap();
            let pc = PcL4t { n_rows: rows as u32, n_blocks: nb as u32 };
            let groups = if kq_two { (rows as u32).div_ceil(16) } else { (rows as u32).div_ceil(8) };
            gpu.run_items(
                &[
                    Item::Dispatch(&ps, bytemuck::bytes_of(&pc), groups),
                    Item::Dispatch(&pf, bytemuck::bytes_of(&pc), groups),
                ],
                1,
            )
            .unwrap();
            let gs = read_f32(&gpu, &bo_s, rows);
            let gf = read_f32(&gpu, &bo_f, rows);
            let diff = gs.iter().zip(&gf).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "KQ fast path differs from stock for {canon:?} rows={rows} k={k}: {diff} words");
            let want = gemv_ref(canon, &codes, &params, rows as u64, k as u64, &xs[0]);
            assert_rel_close(&gf, &want, 1e-4, &format!("gemv_kq fast {canon:?} rows={rows} k={k}"));
        }
    }
}
