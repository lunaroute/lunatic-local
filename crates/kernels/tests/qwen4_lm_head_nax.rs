#![cfg(target_os = "macos")]
//! TDD & isolated microbenchmark suite for the Apple10 (M5+) bit-plane split ranked `Q8_0` LM head
//! (`qwen4_lm_head_nax.metal`).

use anyhow::Result;
use half::f16;
use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE};
use kernels::qwen4::{pipe_dense_verify_nax, verify_nax_ok};
use kernels::qwen4_lm_head::*;
use model::sample::{
    sample, sample_logits_sparse_tiles, sort_survived_tiles, target_distribution, target_distribution_sparse_tiles,
    Rng as SampleRng, SampleCfg,
};
use quant::Canonical;
use vk::{Buf, Gpu, Item};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn i8_range(&mut self) -> i8 {
        (self.next() >> 56) as i8
    }
    fn f32_sym(&mut self, scale: f32) -> f32 {
        (((self.next() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale
    }
}

fn upload<T: bytemuck::Pod>(gpu: &Gpu, data: &[T]) -> Buf {
    let bytes = bytemuck::cast_slice(data);
    let b = gpu.alloc(bytes.len().max(4) as u64).unwrap();
    gpu.write_buf(&b, bytes).unwrap();
    b
}

fn read<T: bytemuck::Pod + Default + Clone>(gpu: &Gpu, buf: &Buf, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut out)).unwrap();
    out
}

/// CPU exact Q8_0 matmul matching `qwen4_verify_nax` (`int8 x int8 -> int32`, scaled by `f16(d) * sa`).
fn cpu_q8_matmul(codes: &[i8], params: &[u16], act_q8: &[i8], act_sa: &[f32], v: usize, k: usize, m: usize) -> Vec<f32> {
    let nb = k / 32;
    let mut out = vec![0.0f32; m * v];
    for t in 0..m {
        for r in 0..v {
            let mut acc = 0.0f32;
            for b in 0..nb {
                let d = f16::from_bits(params[r * nb + b]).to_f32();
                let sa = act_sa[t * nb + b];
                let mut isum = 0i32;
                let w_off = r * k + b * 32;
                let a_off = t * k + b * 32;
                for e in 0..32 {
                    isum += i32::from(codes[w_off + e]) * i32::from(act_q8[a_off + e]);
                }
                acc = (isum as f32).mul_add(d * sa, acc);
            }
            out[t * v + r] = acc;
        }
    }
    out
}

/// Quantize FP32 activations `[m, k]` into canonical Q8_0 `(q8, sa)` identically to `warp_quant_store`.
fn quantize_act_q8(x: &[f32], m: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let nb = k / 32;
    let mut q8 = vec![0i8; m * k];
    let mut sa = vec![0.0f32; m * nb];
    for t in 0..m {
        for b in 0..nb {
            let off = t * k + b * 32;
            let amax = x[off..off + 32].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sa[t * nb + b] = amax / 127.0;
            for e in 0..32 {
                q8[off + e] = (x[off + e] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q8, sa)
}

fn top_k_sorted(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut pairs: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k);
    pairs
}

fn assert_top_k_close(got: &[(u32, f32)], want: &[(u32, f32)], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: top-k len mismatch");
    let mut max_err = 0.0f32;
    let mut max_lim = tol;
    for (idx, (&(gid, gv), &(wid, wv))) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(gid, wid, "{ctx}: top-k rank {idx} id mismatch (got=({gid},{gv}) want=({wid},{wv}))");
        let err = (gv - wv).abs();
        let lim = tol.max(wv.abs() * 5e-7); // <= 2e-5 for |logit| <= 40, <= 4-7 ULPs for synthetic |logit| ~ 110
        assert!(
            err <= lim,
            "{ctx}: rank {idx} id={gid} logit diff {err:.3e} > {lim:.3e} (got={gv} want={wv})"
        );
        max_err = max_err.max(err);
        max_lim = max_lim.max(lim);
    }
    let _ = (max_err, max_lim);
}

fn run_split_lm(
    gpu: &Gpu,
    w0: &Buf,
    w1: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    vocab: u32,
    k: u32,
    m: u32,
    splits: u32,
    most: u32,
    write_logits: bool,
    dynamic_cfg: bool,
) -> Result<(Vec<u32>, Vec<f32>, u32, u32)> {
    let nb = k / 32;
    let nt = n_tiles(vocab);
    let ranked = gpu.alloc(ranked_rows_bytes(m))?;
    let sum_a = gpu.alloc(sum_a_bytes(m, k))?;
    let out_logits = gpu.alloc((u64::from(m) * u64::from(vocab) * 4).max(4))?;
    // Poison out_logits with +999.0 to verify rejected tiles overwrite stale data with -inf!
    if write_logits {
        let poison = vec![999.0f32; (m * vocab) as usize];
        gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
    }
    let out_am = gpu.alloc(tile_am_bytes(m, vocab))?;
    let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(gpu, &[most, 0u32, 0u32, 0u32]);

    let p_prep = pipe_rank_rows(gpu, act_q8, act_sa, &ranked, &sum_a, &cfg_stats)?;
    let p_lm = pipe_lm_head_split_nax(
        gpu,
        m,
        splits,
        write_logits,
        dynamic_cfg,
        w0,
        w1,
        src_codes,
        src_params,
        norms,
        act_q8,
        act_sa,
        &sum_a,
        &ranked,
        &out_logits,
        &out_am,
        &cfg_stats,
    )?;
    let p_red = pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    let pc_prep = PcLmPrep { m, n_blocks: nb, pad0: 0, pad1: 0 };
    let pc_lm = PcLmSplit {
        n_rows: vocab,
        n_blocks: nb,
        most: if dynamic_cfg { 0 } else { most },
        flags: 1, // track tile survival stats
    };
    let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);

    gpu.run_items(
        &[
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ],
        1,
    )?;

    let argmax = read::<u32>(gpu, &out_argmax, m as usize);
    let logits = if write_logits { read::<f32>(gpu, &out_logits, (m * vocab) as usize) } else { Vec::new() };
    let stats = read::<u32>(gpu, &cfg_stats, 4);
    Ok((argmax, logits, stats[2], stats[3]))
}

#[test]
fn repack_roundtrip_and_norms_match_cpu() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let mut rng = Rng(0xA11CE_CAFE_1234);
    for &(vocab, k) in &[(1000usize, 2048usize), (4099usize, 2048usize)] {
        let nb = k / 32;
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes {
            *c = rng.i8_range();
        }
        // Explicitly cover extreme int8 values in row 0.
        for e in 0..32 {
            codes[e] = [-128i8, -127, -16, -8, -1, 0, 1, 7, 8, 15, 126, 127][e % 12];
        }
        for (idx, p) in params.iter_mut().enumerate() {
            let d = if idx == 0 { 0.0 } else if idx == 1 { -0.05 } else { rng.f32_sym(0.1) };
            *p = f16::from_f32(d).to_bits();
        }

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;

        let w0 = read::<u8>(&gpu, &b_w0, w0_bytes(vocab as u32, k as u32) as usize);
        let w1 = read::<u8>(&gpu, &b_w1, w1_bytes(vocab as u32, k as u32) as usize);
        let norms = read::<f32>(&gpu, &b_norms, (n_tiles(vocab as u32) * 32) as usize);
        assert_eq!(w1.len(), (n_tiles(vocab as u32) as usize) * nb * 384);

        // Verify bit-for-bit 5-bit leading code packing (`w0`), 3-bit residual packing (`w1`), and exact residual norms.
        for r in 0..vocab {
            let tile = r / 32;
            let lane = r % 32;
            let j_grp = lane >> 3;
            let y_row = lane & 7;
            let tile_w0 = &w0[tile * nb * 640..(tile + 1) * nb * 640];
            let tile_w1 = &w1[tile * nb * 384..(tile + 1) * nb * 384];
            let mut moved_sq = 0.0f64;
            let mut whole_sq = 0.0f64;
            for b in 0..nb {
                let p0 = &tile_w0[b * 640..(b + 1) * 640];
                let p1 = &tile_w1[b * 384..(b + 1) * 384];
                let fd = f16::from_bits(params[r * nb + b]).to_f32() as f64;
                let mut blk_m = 0.0f64;
                let mut blk_w = 0.0f64;
                for c in 0..4 {
                    let slot = lane * 4 + c;
                    let hi_byte = (y_row * 4 + c) * 4 + j_grp;
                    let low4 = u32::from_le_bytes(p0[slot * 4..slot * 4 + 4].try_into().unwrap());
                    let hi1 = p0[512 + hi_byte] as u32;
                    let lo2_off = (if j_grp < 2 { 0 } else { 128 }) + ((y_row * 4 + c) * 2 + (j_grp & 1)) * 2;
                    let lo2 = u16::from_le_bytes(p1[lo2_off..lo2_off + 2].try_into().unwrap()) as u32;
                    let b2 = p1[256 + hi_byte] as u32;
                    for i in 0..4 {
                        let q5_lo_got = (((low4 >> (4 * i)) & 0xF) as i32) - ((((hi1 >> i) & 1) as i32) << 4);
                        let q5_hi_got = (((low4 >> (16 + 4 * i)) & 0xF) as i32) - ((((hi1 >> (4 + i)) & 1) as i32) << 4);
                        let q3_lo_got = (((lo2 >> (2 * i)) & 3) | (((b2 >> i) & 1) << 2)) as i32;
                        let q3_hi_got = (((lo2 >> (8 + 2 * i)) & 3) | (((b2 >> (4 + i)) & 1) << 2)) as i32;
                        let ql_exp = codes[r * k + b * 32 + 4 * c + i];
                        let qh_exp = codes[r * k + b * 32 + 16 + 4 * c + i];
                        assert_eq!(q5_lo_got, i32::from(ql_exp >> 3), "lo q5 mismatch r={r} b={b} c={c} i={i}");
                        assert_eq!(q5_hi_got, i32::from(qh_exp >> 3), "hi q5 mismatch r={r} b={b} c={c} i={i}");
                        assert_eq!(q3_lo_got, i32::from((ql_exp as u8) & 7), "lo q3 mismatch r={r} b={b} c={c} i={i}");
                        assert_eq!(q3_hi_got, i32::from((qh_exp as u8) & 7), "hi q3 mismatch r={r} b={b} c={c} i={i}");
                        assert_eq!(8 * q5_lo_got + q3_lo_got, i32::from(ql_exp), "lo 5+3 reconstruct mismatch r={r}");
                        assert_eq!(8 * q5_hi_got + q3_hi_got, i32::from(qh_exp), "hi 5+3 reconstruct mismatch r={r}");

                        let tl = (ql_exp as u8 & 7) as f64 - 3.5;
                        let th = (qh_exp as u8 & 7) as f64 - 3.5;
                        blk_m += tl * tl + th * th;
                        blk_w += (ql_exp as f64).powi(2) + (qh_exp as f64).powi(2);
                    }
                }
                moved_sq += fd * fd * blk_m;
                whole_sq += fd * fd * blk_w;
            }
            let norm_exp = moved_sq.sqrt() * (1.0 + 2.0f64.powi(-10)) + whole_sq.sqrt() * 2.0f64.powi(-11);
            let rel = (f64::from(norms[r]) - norm_exp).abs() / norm_exp.max(1e-12);
            assert!(rel < 1e-5, "norm mismatch at r={r}: got={} exp={} rel={rel}", norms[r], norm_exp);
        }
        // Padding rows must have zero norms and zero `w1` residual codes.
        for r in vocab..(n_tiles(vocab as u32) * 32) as usize {
            assert_eq!(norms[r], 0.0, "padding norm nonzero at r={r}");
            let tile = r / 32;
            let lane = r % 32;
            let j_grp = lane >> 3;
            let y_row = lane & 7;
            let tile_w1 = &w1[tile * nb * 384..(tile + 1) * nb * 384];
            for b in 0..nb {
                let p1 = &tile_w1[b * 384..(b + 1) * 384];
                for c in 0..4 {
                    let hi_byte = (y_row * 4 + c) * 4 + j_grp;
                    let lo2_off = (if j_grp < 2 { 0 } else { 128 }) + ((y_row * 4 + c) * 2 + (j_grp & 1)) * 2;
                    assert_eq!(u16::from_le_bytes(p1[lo2_off..lo2_off + 2].try_into().unwrap()), 0, "padding w1 lo2 nonzero r={r}");
                    assert_eq!(p1[256 + hi_byte], 0, "padding w1 b2 nonzero r={r}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ranked_and_full_exactness_all_shapes() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let mut rng = Rng(0xDEADBEEF_10203040);
    let k = 2048usize;
    let nb = k / 32;

    for &vocab in &[1000usize, 4099usize] {
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes {
            *c = rng.i8_range();
        }
        for p in &mut params {
            *p = f16::from_f32(rng.f32_sym(0.0008)).to_bits();
        }
        // Make 25 planted rows peaked with different signs so top-20 is realistic across the vocab.
        let mut x_f32 = vec![0.0f32; 32 * k];
        for v in &mut x_f32 {
            *v = rng.f32_sym(1.5);
        }
        let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);
        for t in 0..32 {
            for rank in 0..24 {
                let r = (t * 173 + rank * 197 + 13) % vocab;
                let gain = 0.00045 * (1.0 - rank as f32 * 0.025);
                for b in 0..nb {
                    params[r * nb + b] = f16::from_f32(gain).to_bits();
                    for e in 0..32 {
                        codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                    }
                }
            }
        }

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
        let b_act_q8 = upload(&gpu, &act_q8);
        let b_act_sa = upload(&gpu, &act_sa);

        let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 32);

        for &m in &[1u32, 2, 4, 8, 16, 32] {
            for &splits in &[4u32, 8] {
                // 1. Full mode (most = 0): exact across all rows & columns.
                let (am_full, lg_full, _, _) = run_split_lm(
                    &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                    vocab as u32, k as u32, m, splits, 0, true, false,
                )?;
                let mut max_diff = 0.0f32;
                for i in 0..(m as usize * vocab) {
                    max_diff = max_diff.max((lg_full[i] - cpu_ref[i]).abs());
                }
                assert!(
                    max_diff < 1e-4,
                    "full mode diff too large (V={vocab} M={m} splits={splits}): max_diff={max_diff}"
                );
                for t in 0..m as usize {
                    let top1 = top_k_sorted(&cpu_ref[t * vocab..(t + 1) * vocab], 1)[0].0;
                    assert_eq!(am_full[t], top1, "full argmax mismatch V={vocab} M={m} t={t}");
                }

                // 2. Greedy ranked (most = 1, WRITE_LOGITS = 0): exact argmax.
                let (am_g, _, _, _) = run_split_lm(
                    &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                    vocab as u32, k as u32, m, splits, 1, false, false,
                )?;
                assert_eq!(am_g, am_full, "greedy ranked argmax mismatch V={vocab} M={m} splits={splits}");

                // 3. Top-20 & Top-64 sampled ranked (static + dynamic cfg): exact top-K IDs & logits <= 2e-5!
                for &(most, dyn_cfg) in &[(20u32, false), (20u32, true), (64u32, true)] {
                    let (am_r, lg_r, _, _) = run_split_lm(
                        &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                        vocab as u32, k as u32, m, splits, most, true, dyn_cfg,
                    )?;
                    assert_eq!(am_r, am_full, "ranked most={most} argmax mismatch V={vocab} M={m}");
                    for t in 0..m as usize {
                        let ref_top = top_k_sorted(&lg_full[t * vocab..(t + 1) * vocab], most as usize);
                        let got_top = top_k_sorted(&lg_r[t * vocab..(t + 1) * vocab], most as usize);
                        assert_top_k_close(
                            &got_top,
                            &ref_top,
                            2e-5,
                            &format!("V={vocab} M={m} splits={splits} most={most} dyn={dyn_cfg} t={t}"),
                        );
                        // Every non-finite entry must be -inf (never NaN or +inf).
                        for &v in &lg_r[t * vocab..(t + 1) * vocab] {
                            assert!(v.is_finite() || (v.is_infinite() && v.is_sign_negative()), "bad logit {v}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ranked_adversarial_edge_cases() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 4096usize;
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x5150_9988_7766);

    // Base random negative-shifted weights.
    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for c in &mut codes {
        *c = rng.i8_range();
    }
    for p in &mut params {
        *p = f16::from_f32(0.005).to_bits();
    }

    // Build M=4 adversarial inputs:
    // row 0: near-tie between token 5 (tile 0) and token 4090 (last tile), with token 4090 slightly higher!
    // row 1: EXACT tie between token 7 (tile 0) and token 4000 (distant tile) -> token 7 MUST win!
    // row 2: ALL NEGATIVE logits (-50..-10) across entire vocab!
    // row 3: ZERO input vector -> token 0 MUST win, top-20 must be 0..20 all 0.0!
    let mut x_f32 = vec![0.0f32; 4 * k];
    for i in 0..k {
        x_f32[0 * k + i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        x_f32[1 * k + i] = 1.0;
        x_f32[2 * k + i] = 1.0;
        x_f32[3 * k + i] = 0.0;
    }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 4, k);

    // Make all rows negative for row 2 (`x = +1`): set codes to negative for most rows.
    for r in 0..vocab {
        for i in 0..k {
            codes[r * k + i] = -((rng.next() % 40 + 10) as i8);
        }
    }
    // Row 0 near-tie: token 5 and token 4090 aligned with row 0, token 4090 differs by +1 in last trailing bit!
    for i in 0..k {
        let v = if i % 2 == 0 { 64i8 } else { -64i8 };
        codes[5 * k + i] = v;
        codes[4090 * k + i] = v;
    }
    codes[4090 * k + 0] = 65; // +1 in trailing bit 0 -> tiny margin above token 5!
    for b in 0..nb {
        params[5 * nb + b] = f16::from_f32(0.01).to_bits();
        params[4090 * nb + b] = f16::from_f32(0.01).to_bits();
    }
    // Row 1 exact tie: token 7 and token 4000 identical.
    for i in 0..k {
        codes[7 * k + i] = 32;
        codes[4000 * k + i] = 32;
    }
    for b in 0..nb {
        params[7 * nb + b] = f16::from_f32(0.008).to_bits();
        params[4000 * nb + b] = f16::from_f32(0.008).to_bits();
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let (am_full, lg_full, _, _) = run_split_lm(
        &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 0, true, false,
    )?;
    // Verify row 0 picks 4090, row 1 picks 7, row 3 picks 0, and row 2 max logit is strictly < 0 (Wait: token 7 has +32 so let's check row 2 separately!).
    assert_eq!(am_full[0], 4090, "row 0 near-tie setup check");
    assert_eq!(am_full[1], 7, "row 1 exact-tie setup check");
    assert_eq!(am_full[3], 0, "row 3 zero-input setup check");

    let (am_g, _, _, _) = run_split_lm(
        &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 1, false, false,
    )?;
    assert_eq!(am_g, am_full, "adversarial greedy mismatch");

    let (am_20, lg_20, _, _) = run_split_lm(
        &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 20, true, false,
    )?;
    assert_eq!(am_20, am_full, "adversarial top-20 argmax mismatch");
    for t in 0..4 {
        let ref_top = top_k_sorted(&lg_full[t * vocab..(t + 1) * vocab], 20);
        let got_top = top_k_sorted(&lg_20[t * vocab..(t + 1) * vocab], 20);
        // Row 0 has magnitude ~1310 where 1 ULP ~ 1.2e-4; allow 5e-4 for |logit| ~ 1310 and 2e-5 otherwise.
        let tol = if t == 0 { 5e-4 } else { 2e-5 };
        assert_top_k_close(&got_top, &ref_top, tol, &format!("adversarial row {t}"));
    }

    // Separate pure all-negative test (every single logit in [-80, -10]).
    for c in &mut codes {
        *c = -((rng.next() % 50 + 20) as i8);
    }
    // Make token 3999 the least negative (-10) so it wins.
    for i in 0..k {
        codes[3999 * k + i] = -5;
    }
    let b_codes_neg = upload(&gpu, &codes);
    let (b_w0n, b_w1n, b_normsn) = repack_split_q8_gpu(&gpu, &b_codes_neg, &b_params, vocab as u32, k as u32)?;
    let (am_fn, lg_fn, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_w1n, &b_codes_neg, &b_params, &b_normsn, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 1, 8, 0, true, false,
    )?;
    // Use row 1's all-+1 input as M=1:
    let b_a1 = upload(&gpu, &act_q8[k..2 * k]);
    let b_s1 = upload(&gpu, &act_sa[nb..2 * nb]);
    let (am_fn2, lg_fn2, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_w1n, &b_codes_neg, &b_params, &b_normsn, &b_a1, &b_s1,
        vocab as u32, k as u32, 1, 8, 0, true, false,
    )?;
    let _ = (am_fn, lg_fn);
    assert!(lg_fn2.iter().all(|&v| v < -1.0), "all-negative test must have all logits < -1");
    assert_eq!(am_fn2[0], 3999);
    let (am_gn2, lg_gn2, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_w1n, &b_codes_neg, &b_params, &b_normsn, &b_a1, &b_s1,
        vocab as u32, k as u32, 1, 8, 20, true, false,
    )?;
    assert_eq!(am_gn2, am_fn2);
    assert_top_k_close(&top_k_sorted(&lg_gn2, 20), &top_k_sorted(&lg_fn2, 20), 2e-4, "all-negative top-20");
    Ok(())
}

#[test]
fn isolated_lm_head_bench_248k() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 248_320usize;
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x2026_1227_7777);

    // Fill 248,320 x 2048 Q8_0 weights with realistic LLM LM-head statistics:
    // unit-scale rows (std ~ 0.03 per element -> ||w||_2 ~ 1.35) + peaked top-20 tokens per row.
    // Repeat an 8191-row random pool so setup takes < 0.2s.
    let pool_rows = 4096usize;
    let mut pool_c = vec![0i8; pool_rows * k];
    let mut pool_p = vec![0u16; pool_rows * nb];
    for c in &mut pool_c {
        *c = ((rng.next() % 161) as i32 - 80) as i8;
    }
    for p in &mut pool_p {
        *p = f16::from_f32(0.00055).to_bits(); // ~0.03 per element
    }
    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for r in 0..vocab {
        let pr = r % pool_rows;
        codes[r * k..(r + 1) * k].copy_from_slice(&pool_c[pr * k..(pr + 1) * k]);
        params[r * nb..(r + 1) * nb].copy_from_slice(&pool_p[pr * nb..(pr + 1) * nb]);
    }

    let mut x_f32 = vec![0.0f32; 32 * k];
    for v in &mut x_f32 {
        *v = rng.f32_sym(1.7); // ||x||_2 ~ 44 (realistic RMSNormed hidden state)
    }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);
    // Plant realistic peaked top-20 tokens in the first 4096 ids (common BPE tokens) for each row.
    for t in 0..32 {
        for rank in 0..20 {
            let r = (rank * 173 + t * 7 + 5) % 4096;
            let d = 0.00070 * (1.0 - rank as f32 * 0.025);
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(d).to_bits();
                for e in 0..32 {
                    codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                }
            }
        }
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let t_rep = std::time::Instant::now();
    let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let repack_ms = t_rep.elapsed().as_secs_f64() * 1e3;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let nt = n_tiles(vocab as u32);
    let ranked = gpu.alloc(ranked_rows_bytes(32))?;
    let sum_a = gpu.alloc(sum_a_bytes(32, k as u32))?;
    let out_logits = gpu.alloc((32 * vocab * 4) as u64)?;
    let out_am = gpu.alloc(tile_am_bytes(32, vocab as u32))?;
    let out_argmax = gpu.alloc(32 * 4)?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(&gpu, &[0u32; 4]);
    let p_prep = pipe_rank_rows(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats)?;
    let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    eprintln!("\n=== Isolated 248,320 x 2048 Q8_0 LM Head Bench (repack={repack_ms:.2} ms) ===");
    for &m in &[1u32, 4, 8, 16, 32] {
        // Baseline unsplit `pipe_dense_verify_nax` (greedy mode=2 and full mode=0).
        let p_base_g = pipe_dense_verify_nax(&gpu, Canonical::Q8, m, 32, 8, &b_codes, &b_params, &b_act_q8, &b_act_sa, &out_am)?;
        let p_base_f = pipe_dense_verify_nax(&gpu, Canonical::Q8, m, 32, 8, &b_codes, &b_params, &b_act_q8, &b_act_sa, &out_logits)?;
        let pc_bg: [u32; 3] = [vocab as u32, nb as u32, 2];
        let pc_bf: [u32; 3] = [vocab as u32, nb as u32, 0];
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);

        let time_rec = |items: &[Item]| -> Result<f64> {
            let rec = gpu.record_items(items)?;
            for _ in 0..3 {
                gpu.submit_recorded(&rec)?;
            }
            let mut ts = Vec::with_capacity(11);
            for _ in 0..11 {
                ts.push(gpu.submit_recorded(&rec)? * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            Ok(ts[5])
        };

        let base_g_ms = time_rec(&[
            Item::Dispatch2(&p_base_g, bytemuck::cast_slice(&pc_bg), nt, 1, false),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ])?;
        let base_f_ms = time_rec(&[
            Item::Dispatch2(&p_base_f, bytemuck::cast_slice(&pc_bf), nt, 1, false),
        ])?;

        // Read baseline full logits & argmax for exactness verification at V=248,320!
        let ref_argmax = read::<u32>(&gpu, &out_argmax, m as usize);
        let ref_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);

        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        for &splits in &[4u32, 8] {
            let p_rg = pipe_lm_head_split_nax(&gpu, m, splits, false, false, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a, &ranked, &out_logits, &out_am, &cfg_stats)?;
            let p_rs = pipe_lm_head_split_nax(&gpu, m, splits, true, false, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a, &ranked, &out_logits, &out_am, &cfg_stats)?;

            let pc_g = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 1, flags: 1 };
            let rg_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rg, bytemuck::bytes_of(&pc_g), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_g = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_g = 100.0 * (1.0 - st_g[2] as f64 / st_g[3].max(1) as f64);
            let got_am_g = read::<u32>(&gpu, &out_argmax, m as usize);
            assert_eq!(got_am_g, ref_argmax, "248K greedy mismatch M={m} splits={splits}");

            let pc_20 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 20, flags: 1 };
            let r20_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_20), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_20 = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_20 = 100.0 * (1.0 - st_20[2] as f64 / st_20[3].max(1) as f64);
            let got_lg_20 = read::<f32>(&gpu, &out_logits, m as usize * vocab);

            let pc_64 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 64, flags: 1 };
            let r64_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_64), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_64 = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_64 = 100.0 * (1.0 - st_64[2] as f64 / st_64[3].max(1) as f64);

            let pc_f = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 0, flags: 0 };
            let full_ms = time_rec(&[
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_f), nt, 1, false),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let got_lg_f = read::<f32>(&gpu, &out_logits, m as usize * vocab);
            let mut max_d = 0.0f32;
            for i in 0..(m as usize * vocab) {
                max_d = max_d.max((got_lg_f[i] - ref_logits[i]).abs());
            }
            if splits == 8 {
                assert_eq!(max_d, 0.0, "248K splits=8 full must be bit-identical to base_f");
            } else {
                assert!(max_d < 1e-4, "248K full diff={max_d} M={m} splits={splits}");
            }
            for t in 0..m as usize {
                assert_top_k_close(
                    &top_k_sorted(&got_lg_20[t * vocab..(t + 1) * vocab], 20),
                    &top_k_sorted(&got_lg_f[t * vocab..(t + 1) * vocab], 20),
                    2e-5,
                    &format!("248K top-20 M={m} splits={splits} t={t}"),
                );
            }

            eprintln!(
                "M={m:2} splits={splits} | base_g={base_g_ms:.3}ms base_f={base_f_ms:.3}ms | \
                 rank_g={rg_ms:.3}ms (rej={rej_g:5.1}%, d={:+.3}ms) | \
                 rank_k20={r20_ms:.3}ms (rej={rej_20:5.1}%, d={:+.3}ms) | \
                 rank_k64={r64_ms:.3}ms (rej={rej_64:5.1}%) | full={full_ms:.3}ms",
                rg_ms - base_g_ms,
                r20_ms - base_f_ms,
            );
        }
    }
    Ok(())
}

/// Verifies:
/// 1. Non-power-of-2 multi-lane widths (`M = 12, 20, 24, 28`) match CPU/full exactness.
/// 2. `cfg_stats[1]` active-row bitmask prevents unused zero padding rows (e.g. `p.tree.tokens.len() < p.width`
///    in `pass_for_lanes`) from destroying Pass-1 tile rejection (`rej == 0%` without mask vs `> 90%` with mask).
/// 3. Passing `most > LM_HEAD_RANKED_MAX_K` (`80`) safely falls back to exact full-vocab logits without OOB writes
///    into adjacent `RankedRow` entries.
#[test]
fn multilane_widths_row_mask_and_most_oob_guard() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 8192usize;
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x2026_1227_BEEF);

    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for c in &mut codes {
        *c = ((rng.next() % 161) as i32 - 80) as i8;
    }
    for p in &mut params {
        *p = f16::from_f32(0.00055).to_bits();
    }
    let mut x_f32 = vec![0.0f32; 28 * k];
    for v in &mut x_f32 {
        *v = rng.f32_sym(1.7);
    }
    // Zero out row 11 to simulate an unused padding row in a 12-row multi-lane pass (`p.tree.tokens.len() < p.width`).
    x_f32[11 * k..12 * k].fill(0.0);
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 28, k);
    for t in 0..28 {
        if t == 11 {
            continue;
        }
        for rank in 0..20 {
            let r = (rank * 173 + t * 7 + 5) % 256;
            let d = 0.00075 * (1.0 - rank as f32 * 0.025);
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(d).to_bits();
                for e in 0..32 {
                    codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                }
            }
        }
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);
    let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 28);

    // 1. Non-power-of-2 multi-lane widths M = 12, 20, 24, 28 (`PASS_WIDTHS`).
    for &m in &[12u32, 20, 24, 28] {
        let (am_f, lg_f, _, _) = run_split_lm(
            &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
            vocab as u32, k as u32, m, 4, 0, true, true,
        )?;
        let mut max_diff = 0.0f32;
        for i in 0..(m as usize * vocab) {
            max_diff = max_diff.max((lg_f[i] - cpu_ref[i]).abs());
        }
        assert!(max_diff < 1e-4, "M={m} full diff={max_diff}");
        let (am_r, lg_r, _, _) = run_split_lm(
            &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
            vocab as u32, k as u32, m, 4, 20, true, true,
        )?;
        assert_eq!(am_r, am_f, "M={m} ranked argmax mismatch");
        for t in 0..m as usize {
            assert_top_k_close(
                &top_k_sorted(&lg_r[t * vocab..(t + 1) * vocab], 20),
                &top_k_sorted(&lg_f[t * vocab..(t + 1) * vocab], 20),
                2e-5,
                &format!("M={m} t={t} top-20"),
            );
        }
    }

    // 2. Unused zero padding row (row 11) on 65,536-vocab (2,048 tiles, well past first GPU wave):
    //    - Unmasked (`row_mask = 0`): zero row 11 poisons Pass-1 rejection -> 0.0% rejected (2048/2048 survive!).
    //    - Masked (`row_mask = 0x7FF`): zero row 11 is skipped -> >80% rejected and active rows 0..11 match exact argmax!
    {
        let v_big = 65_536usize;
        let m = 12u32;
        let nt = n_tiles(v_big as u32);
        // Repeat the 8192-row random pool to 65,536 rows (peaked rows stay in tiles 0..8).
        let mut codes_big = vec![0i8; v_big * k];
        let mut params_big = vec![0u16; v_big * nb];
        for r in 0..v_big {
            let src = if r < vocab { r } else { 256 + (r % (vocab - 256)) };
            codes_big[r * k..(r + 1) * k].copy_from_slice(&codes[src * k..(src + 1) * k]);
            params_big[r * nb..(r + 1) * nb].copy_from_slice(&params[src * nb..(src + 1) * nb]);
        }
        let b_cb = upload(&gpu, &codes_big);
        let b_pb = upload(&gpu, &params_big);
        let (b_w0b, b_w1b, b_nb) = repack_split_q8_gpu(&gpu, &b_cb, &b_pb, v_big as u32, k as u32)?;
        let ranked = gpu.alloc(ranked_rows_bytes(m))?;
        let sum_a = gpu.alloc(sum_a_bytes(m, k as u32))?;
        let out_logits = gpu.alloc((u64::from(m) * v_big as u64 * 4).max(4))?;
        let out_am = gpu.alloc(tile_am_bytes(m, v_big as u32))?;
        let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
        let dummy = gpu.alloc(16)?;
        let cfg_stats = upload(&gpu, &[1u32, 0u32, 0u32, 0u32]);
        let p_prep = pipe_rank_rows(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats)?;
        let p_lm = pipe_lm_head_split_nax(
            &gpu, m, 4, true, true, &b_w0b, &b_w1b, &b_cb, &b_pb, &b_nb,
            &b_act_q8, &b_act_sa, &sum_a, &ranked, &out_logits, &out_am, &cfg_stats,
        )?;
        let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;
        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        let pc_lm = PcLmSplit { n_rows: v_big as u32, n_blocks: nb as u32, most: 0, flags: 1 };
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);
        let items = [
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ];

        // Unmasked: zero row 11 forces all tiles to survive Pass 1.
        gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[1u32, 0u32, 0u32, 0u32]))?;
        gpu.run_items(&items, 1)?;
        let st_unmasked = read::<u32>(&gpu, &cfg_stats, 4);
        assert_eq!(st_unmasked[2], st_unmasked[3], "unmasked zero row should keep 100% of tiles");

        // Masked (`row_mask = 0x7FF`): zero row 11 is skipped -> high tile rejection + exact active argmax!
        let row_mask = (1u32 << 11) - 1;
        gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[1u32, row_mask, 0u32, 0u32]))?;
        gpu.run_items(&items, 1)?;
        let st = read::<u32>(&gpu, &cfg_stats, 4);
        let rej = 1.0 - (st[2] as f64 / st[3].max(1) as f64);
        eprintln!(
            "V={v_big} M=12 (row 11 zero): unmasked={}/{} (0.0% rej), row_mask=0x{row_mask:x} -> {}/{} ({:.1}% rej)",
            st_unmasked[2], st_unmasked[3], st[2], st[3], rej * 100.0
        );
        assert!(
            rej > 0.80,
            "unused zero row poisoned Pass-1 tile rejection despite row_mask: survived={}/{} (rej={:.1}%)",
            st[2], st[3], rej * 100.0
        );
        let got_am = read::<u32>(&gpu, &out_argmax, m as usize);
        for t in 0..11 {
            let want = top_k_sorted(&cpu_ref[t * vocab..(t + 1) * vocab], 1)[0].0;
            assert_eq!(got_am[t], want, "masked row_mask argmax mismatch on active row {t}");
        }
    }

    // 3. `most > LM_HEAD_RANKED_MAX_K` (`most = 80`): must fall back cleanly to exact full-vocab logits without OOB!
    {
        let m = 4u32;
        let (am_80, lg_80, survived, total) = run_split_lm(
            &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
            vocab as u32, k as u32, m, 4, 80, true, true,
        )?;
        assert_eq!(survived, total, "most=80 (>64) should run full exact pass on all tiles");
        let mut max_diff = 0.0f32;
        for i in 0..(m as usize * vocab) {
            max_diff = max_diff.max((lg_80[i] - cpu_ref[i]).abs());
        }
        assert!(max_diff < 1e-4, "most=80 full fallback diff={max_diff}");
        for t in 0..m as usize {
            let want = top_k_sorted(&cpu_ref[t * vocab..(t + 1) * vocab], 1)[0].0;
            assert_eq!(am_80[t], want, "most=80 argmax mismatch on row {t}");
        }
    }
    Ok(())
}

/// Integration test at `vocab = 4096` (closing rev-w3 Finding #6):
/// exercises zero-write compact `survived_tiles` + `row_mask` + `most = 0, 1, 20, 32` + `most > 64` clamp,
/// and proves bit-for-bit equality of `target_distribution_sparse_tiles` / `sample_logits_sparse_tiles`
/// against full dense `target_distribution` / `sample` even with poisoned (`+999.0`) rejected tiles.
#[test]
fn compact_survived_tiles_vocab_4096_integration() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 4096usize;
    let k = 2048usize;
    let nb = k / 32;
    let nt = n_tiles(vocab as u32);
    let mut rng = Rng(0x4096_C0DE_2026);

    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for c in &mut codes {
        *c = ((rng.next() % 161) as i32 - 80) as i8;
    }
    for p in &mut params {
        *p = f16::from_f32(0.00055).to_bits();
    }
    let mut x_f32 = vec![0.0f32; 16 * k];
    for v in &mut x_f32 {
        *v = rng.f32_sym(1.7);
    }
    // Zero out row 11 to test `row_mask` skipping inactive rows.
    x_f32[11 * k..12 * k].fill(0.0);
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 16, k);

    // Plant peaked top-32 rows across 32 distinct tiles (tiles 0..32) so strong tile rejection occurs at most<=32.
    for t in 0..16 {
        if t == 11 {
            continue;
        }
        for rank in 0..32 {
            let r = rank * 32 + (t * 2 + (rank & 1)) % 32;
            let d = 0.00080 * (1.0 - rank as f32 * 0.015);
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(d).to_bits();
                for e in 0..32 {
                    codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                }
            }
        }
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);
    let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 16);

    let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    for &m in &[1u32, 4, 8, 12, 16] {
        let ranked = gpu.alloc(ranked_rows_bytes(m))?;
        let sum_a = gpu.alloc(sum_a_bytes(m, k as u32))?;
        let out_logits = gpu.alloc((u64::from(m) * vocab as u64 * 4).max(4))?;
        let out_am = gpu.alloc(tile_am_bytes(m, vocab as u32))?;
        let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
        let dummy = gpu.alloc(16)?;
        let cfg_stats = upload(&gpu, &[0u32; 4]);
        let survived_buf = gpu.alloc(survived_tiles_bytes(vocab as u32))?;

        let p_prep = pipe_rank_rows_compact(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats, &survived_buf)?;
        let p_lm = pipe_lm_head_split_nax_compact(
            &gpu, m, 4, true, true,
            &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
            &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
        )?;
        let p_prep_leg = pipe_rank_rows(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats)?;
        let p_lm_leg = pipe_lm_head_split_nax(
            &gpu, m, 4, true, true,
            &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
            &ranked, &out_logits, &out_am, &cfg_stats,
        )?;
        let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;
        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        let pc_lm = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 0, flags: 1 };
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);
        let items = [
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ];
        let items_leg = [
            Item::Dispatch2(&p_prep_leg, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm_leg, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ];

        // Active row mask: exclude zero row 11 when m >= 12.
        let active_mask: u32 = if m >= 12 { ((1u32 << m) - 1) & !(1u32 << 11) } else { 0u32 };

        // First capture exact full logits (`most = 0`) as GPU ground truth.
        let poison = vec![999.0f32; m as usize * vocab];
        gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
        gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[0u32, active_mask, 0, 0]))?;
        gpu.run_items(&items, 1)?;
        let surv_full = read::<u32>(&gpu, &survived_buf, 1 + nt as usize);
        assert_eq!(surv_full[0], LM_HEAD_TILES_FULL_SENTINEL, "most=0 must set FULL sentinel");
        assert!(decode_survived_tiles(&surv_full).is_none());
        let full_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);
        let full_am = read::<u32>(&gpu, &out_argmax, m as usize);
        let mut max_diff = 0.0f32;
        for i in 0..(m as usize * vocab) {
            max_diff = max_diff.max((full_logits[i] - cpu_ref[i]).abs());
        }
        assert!(max_diff < 1e-4, "V=4096 full diff={max_diff} m={m}");

        // Test ranked `most = 1, 20, 32` AND `most = 80 (>64 clamp)`.
        for &most in &[1u32, 20, 32, 80] {
            gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
            gpu.write_buf(&survived_buf, bytemuck::cast_slice(&vec![0xDEAD_BEEFu32; 1 + nt as usize]))?;
            gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[most, active_mask, 0, 0]))?;
            gpu.run_items(&items, 1)?;

            let st = read::<u32>(&gpu, &cfg_stats, 4);
            let surv_raw = read::<u32>(&gpu, &survived_buf, 1 + nt as usize);
            let got_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);
            let got_am = read::<u32>(&gpu, &out_argmax, m as usize);

            if most > LM_HEAD_RANKED_MAX_K {
                assert_eq!(surv_raw[0], LM_HEAD_TILES_FULL_SENTINEL, "most={most} (>64) must set FULL sentinel");
                assert!(decode_survived_tiles(&surv_raw).is_none());
                assert_eq!(st[2], st[3], "most={most} (>64) must run all tiles");
                assert_eq!(got_logits, full_logits, "most={most} (>64) must match full logits bit-for-bit");
                assert_eq!(got_am, full_am, "most={most} (>64) argmax mismatch");
                continue;
            }

            let tiles = decode_survived_tiles(&surv_raw).expect("ranked pass must emit compact tile list");
            assert_eq!(tiles.len(), st[2] as usize, "survived_tiles count must equal cfg_stats[2]");
            assert!(!tiles.is_empty() && tiles.len() <= nt as usize);

            // Every tile in `survived_tiles` must be unique and < nt.
            let mut seen = vec![false; nt as usize];
            for &tile in tiles {
                assert!(tile < nt, "OOB tile {tile} >= {nt}");
                assert!(!seen[tile as usize], "duplicate tile {tile} in survived_tiles");
                seen[tile as usize] = true;
            }

            // Zero-write verification: rejected tiles MUST retain the untouched +999.0 poison,
            // and surviving tiles must match `full_logits` within <= 2e-5 (true 5+3 FP32 rounding).
            for tile in 0..nt as usize {
                let start = tile * LM_HEAD_TILE_COLS as usize;
                let end = (start + LM_HEAD_TILE_COLS as usize).min(vocab);
                if !seen[tile] {
                    for t in 0..m as usize {
                        for c in start..end {
                            assert_eq!(
                                got_logits[t * vocab + c], 999.0f32,
                                "rejected tile {tile} was written! m={m} most={most}"
                            );
                        }
                    }
                } else {
                    for t in 0..m as usize {
                        for c in start..end {
                            let fv = full_logits[t * vocab + c];
                            let diff = (got_logits[t * vocab + c] - fv).abs();
                            let lim = 2e-5_f32.max(fv.abs() * 5e-7);
                            assert!(
                                diff <= lim,
                                "surviving tile {tile} col {c} diff={diff:.3e} > {lim:.3e} (fv={fv})! m={m} most={most} t={t}"
                            );
                        }
                    }
                }
            }

            // Also run legacy COMPACT_TILES=0 at the same `most` to verify bit-exact compact vs legacy invariance!
            gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
            gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[most, active_mask, 0, 0]))?;
            gpu.run_items(&items_leg, 1)?;
            let leg_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);

            // Active rows must match full argmax, exact top-K IDs vs full_logits, AND bit-exact
            // `target_distribution` / `sample` against legacy COMPACT_TILES=0!
            let cfg = SampleCfg { temp: 0.7, top_k: most, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
            for t in 0..m as usize {
                if active_mask != 0 && ((active_mask >> t) & 1) == 0 {
                    continue;
                }
                assert_eq!(got_am[t], full_am[t], "argmax mismatch m={m} most={most} t={t}");
                let (full_ids, full_probs) = target_distribution(&full_logits[t * vocab..(t + 1) * vocab], &cfg);
                let (want_ids, want_probs) = target_distribution(&leg_logits[t * vocab..(t + 1) * vocab], &cfg);
                let (got_ids, got_probs) = target_distribution_sparse_tiles(
                    &got_logits[t * vocab..(t + 1) * vocab],
                    tiles,
                    LM_HEAD_TILE_COLS as usize,
                    vocab,
                    &cfg,
                );
                assert_eq!(got_ids, full_ids, "sparse ids vs full mismatch m={m} most={most} t={t}");
                for (&gp, &fp) in got_probs.iter().zip(full_probs.iter()) {
                    assert!((gp - fp).abs() <= 2e-5, "sparse prob vs full diff m={m} most={most} t={t}");
                }
                assert_eq!(got_ids, want_ids, "sparse ids vs legacy mismatch m={m} most={most} t={t}");
                let got_bits: Vec<u32> = got_probs.iter().map(|v| v.to_bits()).collect();
                let want_bits: Vec<u32> = want_probs.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got_bits, want_bits, "sparse probs bits vs legacy mismatch m={m} most={most} t={t}");

                let mut r1 = SampleRng::new(0x1357_2468 ^ t as u64);
                let mut r2 = r1.clone();
                for _ in 0..4 {
                    assert_eq!(
                        sample_logits_sparse_tiles(&got_logits[t * vocab..(t + 1) * vocab], tiles, LM_HEAD_TILE_COLS as usize, vocab, &cfg, &mut r2),
                        sample(&leg_logits[t * vocab..(t + 1) * vocab], &cfg, &mut r1),
                    );
                    assert_eq!(r2.next_u64(), r1.next_u64());
                }
            }
        }
    }

    // Also verify high rejection + zero-write on rejected tiles well past the first GPU wave (`V = 65,536`, 2048 tiles).
    {
        let v_big = 65_536usize;
        let nt_big = n_tiles(v_big as u32);
        let mut codes_big = vec![0i8; v_big * k];
        let mut params_big = vec![0u16; v_big * nb];
        for r in 0..v_big {
            let src = if r < vocab { r } else { 1024 + (r % (vocab - 1024)) };
            codes_big[r * k..(r + 1) * k].copy_from_slice(&codes[src * k..(src + 1) * k]);
            params_big[r * nb..(r + 1) * nb].copy_from_slice(&params[src * nb..(src + 1) * nb]);
        }
        let b_cb = upload(&gpu, &codes_big);
        let b_pb = upload(&gpu, &params_big);
        let (b_w0b, b_w1b, b_nb) = repack_split_q8_gpu(&gpu, &b_cb, &b_pb, v_big as u32, k as u32)?;
        let m = 12u32;
        let ranked = gpu.alloc(ranked_rows_bytes(m))?;
        let sum_a = gpu.alloc(sum_a_bytes(m, k as u32))?;
        let out_logits = gpu.alloc((u64::from(m) * v_big as u64 * 4).max(4))?;
        let out_am = gpu.alloc(tile_am_bytes(m, v_big as u32))?;
        let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
        let dummy = gpu.alloc(16)?;
        let cfg_stats = upload(&gpu, &[0u32; 4]);
        let survived_buf = gpu.alloc(survived_tiles_bytes(v_big as u32))?;

        let p_prep = pipe_rank_rows_compact(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats, &survived_buf)?;
        let p_lm = pipe_lm_head_split_nax_compact(
            &gpu, m, 4, true, true,
            &b_w0b, &b_w1b, &b_cb, &b_pb, &b_nb, &b_act_q8, &b_act_sa, &sum_a,
            &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
        )?;
        let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;
        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        let pc_lm = PcLmSplit { n_rows: v_big as u32, n_blocks: nb as u32, most: 0, flags: 1 };
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt_big, m * nt_big, 0, 0, 0, 0.0, 0.0);
        let items = [
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt_big, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ];

        // Full reference
        gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[0u32, 0, 0, 0]))?;
        gpu.run_items(&items, 1)?;
        let full_logits = read::<f32>(&gpu, &out_logits, m as usize * v_big);

        // Ranked `most = 20`, `row_mask = 0x7FF` (excluding zero row 11), with poisoned `out_logits`!
        let poison = vec![999.0f32; m as usize * v_big];
        gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
        gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[20u32, 0x7FFu32, 0, 0]))?;
        gpu.run_items(&items, 1)?;
        let surv_raw = read::<u32>(&gpu, &survived_buf, 1 + nt_big as usize);
        let mut tiles = decode_survived_tiles(&surv_raw).expect("compact list").to_vec();
        let n_uniq = sort_survived_tiles(&mut tiles);
        assert_eq!(n_uniq, tiles.len(), "no duplicate tiles");
        let rej = 1.0 - (tiles.len() as f64 / nt_big as f64);
        eprintln!("compact V={v_big} M=12 most=20 row_mask=0x7ff: {}/{} tiles survived ({:.1}% rejected, 0-write)", tiles.len(), nt_big, rej * 100.0);
        assert!(rej > 0.70, "expected >70% rejected tiles, got {:.1}%", rej * 100.0);

        let got_logits = read::<f32>(&gpu, &out_logits, m as usize * v_big);
        let mut seen = vec![false; nt_big as usize];
        for &t in &tiles { seen[t as usize] = true; }
        for tile in 0..nt_big as usize {
            if !seen[tile] {
                // Spot-check first and last column of every rejected tile on row 0 and row 10: must be untouched 999.0!
                let c0 = tile * 32;
                assert_eq!(got_logits[c0], 999.0f32, "rejected tile {tile} modified on row 0");
                assert_eq!(got_logits[10 * v_big + c0 + 31], 999.0f32, "rejected tile {tile} modified on row 10");
            }
        }
        let cfg = SampleCfg { temp: 0.7, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
        for row in 0..11 {
            let want = target_distribution(&full_logits[row * v_big..(row + 1) * v_big], &cfg);
            let got = target_distribution_sparse_tiles(&got_logits[row * v_big..(row + 1) * v_big], &tiles, 32, v_big, &cfg);
            assert_eq!(got.0, want.0, "compact V={v_big} row={row} sparse sampling id mismatch");
            for (&gp, &wp) in got.1.iter().zip(want.1.iter()) {
                assert!((gp - wp).abs() <= 2e-5, "compact V={v_big} row={row} prob diff={}", (gp - wp).abs());
            }
        }
    }
    Ok(())
}

/// Isolated 248,320-vocab compact zero-write vs legacy `-inf` write & sparse CPU sampling benchmark.
#[test]
fn compact_tiles_bench_248k() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 248_320usize;
    let k = 2048usize;
    let nb = k / 32;
    let nt = n_tiles(vocab as u32);
    let mut rng = Rng(0x2026_1227_9999);

    let pool_rows = 4096usize;
    let mut pool_c = vec![0i8; pool_rows * k];
    let mut pool_p = vec![0u16; pool_rows * nb];
    for c in &mut pool_c { *c = ((rng.next() % 161) as i32 - 80) as i8; }
    for p in &mut pool_p { *p = f16::from_f32(0.00055).to_bits(); }
    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for r in 0..vocab {
        let pr = r % pool_rows;
        codes[r * k..(r + 1) * k].copy_from_slice(&pool_c[pr * k..(pr + 1) * k]);
        params[r * nb..(r + 1) * nb].copy_from_slice(&pool_p[pr * nb..(pr + 1) * nb]);
    }
    let mut x_f32 = vec![0.0f32; 16 * k];
    for v in &mut x_f32 { *v = rng.f32_sym(1.7); }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 16, k);
    for t in 0..16 {
        for rank in 0..20 {
            let r = (rank * 173 + t * 7 + 5) % 4096;
            let d = 0.00070 * (1.0 - rank as f32 * 0.025);
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(d).to_bits();
                for e in 0..32 { codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e]; }
            }
        }
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let ranked = gpu.alloc(ranked_rows_bytes(16))?;
    let sum_a = gpu.alloc(sum_a_bytes(16, k as u32))?;
    let out_logits = gpu.alloc_readback((16 * vocab * 4) as u64)?;
    let out_am = gpu.alloc(tile_am_bytes(16, vocab as u32))?;
    let out_argmax = gpu.alloc_readback(16 * 4)?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(&gpu, &[0u32; 4]);
    let survived_buf = gpu.alloc_readback(survived_tiles_bytes(vocab as u32))?;
    let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    let time_once = |rec: &vk::RecordedCmd| -> Result<f64> {
        let mut ts = Vec::with_capacity(9);
        for _ in 0..9 { ts.push(gpu.submit_recorded(rec)? * 1e3); }
        ts.sort_by(f64::total_cmp);
        Ok(ts[4])
    };
    let med = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };

    eprintln!("\n=== Compact Zero-Write vs Legacy -inf Write (V=248,320, K=2048, most=20, 5x A/B) ===");
    let scfg = SampleCfg { temp: 0.7, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
    for &m in &[1u32, 8, 16] {
        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        let pc_lm = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 20, flags: 1 };
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);

        let p_prep_leg = pipe_rank_rows(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats)?;
        let p_lm_leg = pipe_lm_head_split_nax(
            &gpu, m, 4, true, false,
            &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
            &ranked, &out_logits, &out_am, &cfg_stats,
        )?;
        let p_prep_cmp = pipe_rank_rows_compact(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats, &survived_buf)?;
        let p_lm_cmp = pipe_lm_head_split_nax_compact(
            &gpu, m, 4, true, false,
            &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
            &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
        )?;
        let rec_leg = gpu.record_items(&[
            Item::Dispatch2(&p_prep_leg, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm_leg, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ])?;
        let rec_cmp = gpu.record_items(&[
            Item::Dispatch2(&p_prep_cmp, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm_cmp, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ])?;

        // Warmup + exactness check
        gpu.submit_recorded(&rec_leg)?;
        let leg_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);
        gpu.submit_recorded(&rec_cmp)?;
        let cmp_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);
        let surv_raw = read::<u32>(&gpu, &survived_buf, 1 + nt as usize);
        let tiles = decode_survived_tiles(&surv_raw).expect("compact list").to_vec();
        for row in 0..m as usize {
            let want = target_distribution(&leg_logits[row * vocab..(row + 1) * vocab], &scfg);
            let got = target_distribution_sparse_tiles(&cmp_logits[row * vocab..(row + 1) * vocab], &tiles, 32, vocab, &scfg);
            assert_eq!(got, want, "248K compact sparse sampling mismatch M={m} row={row}");
        }

        // Alternating A/B/A/B (5 runs each)
        let (mut t_leg, mut t_cmp) = (Vec::with_capacity(5), Vec::with_capacity(5));
        for _ in 0..5 {
            t_leg.push(time_once(&rec_leg)?);
            t_cmp.push(time_once(&rec_cmp)?);
        }

        // CPU dense vs sparse (sort-once) sampling timing
        let bench_cpu = |f: &dyn Fn()| -> f64 {
            for _ in 0..3 { f(); }
            let mut us = Vec::with_capacity(11);
            for _ in 0..11 {
                let t0 = std::time::Instant::now();
                f();
                us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            us.sort_by(f64::total_cmp);
            us[5]
        };
        let dense_us = bench_cpu(&|| {
            for row in 0..m as usize {
                std::hint::black_box(target_distribution(&leg_logits[row * vocab..(row + 1) * vocab], &scfg));
            }
        });
        let sparse_us = bench_cpu(&|| {
            let mut sorted = tiles.clone();
            let n = sort_survived_tiles(&mut sorted);
            let ord = &sorted[..n];
            for row in 0..m as usize {
                std::hint::black_box(target_distribution_sparse_tiles(&cmp_logits[row * vocab..(row + 1) * vocab], ord, 32, vocab, &scfg));
            }
        });
        eprintln!(
            "M={m:2} | GPU legacy={:.3}ms vs compact={:.3}ms (d={:+.3}ms, {}/{} tiles = {:.1}% surv) | CPU dense={dense_us:.1}us vs sparse={sparse_us:.1}us ({:.1}x)",
            med(&t_leg), med(&t_cmp), med(&t_cmp) - med(&t_leg),
            tiles.len(), nt, 100.0 * tiles.len() as f64 / nt as f64,
            dense_us / sparse_us.max(0.1),
        );
    }
    Ok(())
}

/// Probe: Compact zero-write LM head edge cases — non-multiple-of-32 vocab tails (`1, 17, 33, 1000, 4099`),
/// 100% tile survival (zero input -> all `nt` tiles append to `survived_tiles` without overflow),
/// `M = 32` with `row_mask` bit 31 active, and `most = 0, 1, 64, 65`.
#[test]
fn probe_compact_tiles_tail_vocab_all_survive_and_m32_mask() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x7A11_C0DE_9999);

    for &vocab in &[1usize, 17, 33, 1000, 4099] {
        let nt = n_tiles(vocab as u32);
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes { *c = rng.i8_range(); }
        for p in &mut params { *p = f16::from_f32(rng.f32_sym(0.002)).to_bits(); }

        let mut x_f32 = vec![0.0f32; 32 * k];
        for r in 0..32 {
            // Row 0 = all zero (forces 100% tile survival when active!).
            if r == 0 { continue; }
            for i in 0..k { x_f32[r * k + i] = rng.f32_sym(1.5); }
        }
        let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);
        let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 32);

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
        let b_act_q8 = upload(&gpu, &act_q8);
        let b_act_sa = upload(&gpu, &act_sa);

        for &m in &[1u32, 16, 32] {
            let ranked = gpu.alloc(ranked_rows_bytes(m))?;
            let sum_a = gpu.alloc(sum_a_bytes(m, k as u32))?;
            let out_logits = gpu.alloc((u64::from(m) * vocab as u64 * 4).max(4))?;
            let out_am = gpu.alloc(tile_am_bytes(m, vocab as u32))?;
            let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
            let dummy = gpu.alloc(16)?;
            let cfg_stats = upload(&gpu, &[0u32; 4]);
            // Add 16 extra guard u32s after survived_tiles to catch any overflow past `1 + nt`!
            let guard_words = 16usize;
            let survived_buf = gpu.alloc_readback(survived_tiles_bytes(vocab as u32) + (guard_words * 4) as u64)?;
            let p_prep = pipe_rank_rows_compact(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats, &survived_buf)?;
            let p_lm = pipe_lm_head_split_nax_compact(
                &gpu, m, 4, true, true,
                &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
                &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
            )?;
            let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;
            let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
            let pc_lm = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 0, flags: 1 };
            let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);
            let items = [
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ];

            let poison = vec![999.0f32; m as usize * vocab];
            let masks: &[u32] = if m == 32 { &[0u32, 1u32 << 31, 0x8000_0002u32] } else { &[0u32] };
            for &mask in masks {
                for &most in &[0u32, 1, 20, 64, 65] {
                    gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
                    gpu.write_buf(&survived_buf, bytemuck::cast_slice(&vec![0x5A5A_5A5Au32; 1 + nt as usize + guard_words]))?;
                    gpu.write_buf(&cfg_stats, bytemuck::cast_slice(&[most, mask, 0, 0]))?;
                    gpu.run_items(&items, 1)?;

                    let surv_all = read::<u32>(&gpu, &survived_buf, 1 + nt as usize + guard_words);
                    assert!(
                        surv_all[1 + nt as usize..].iter().all(|&w| w == 0x5A5A_5A5Au32),
                        "survived_tiles OOB write! V={vocab} M={m} most={most} mask=0x{mask:x}"
                    );
                    let got_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);
                    let got_am = read::<u32>(&gpu, &out_argmax, m as usize);

                    if most == 0 || most > LM_HEAD_RANKED_MAX_K {
                        assert_eq!(surv_all[0], LM_HEAD_TILES_FULL_SENTINEL);
                        for i in 0..(m as usize * vocab) {
                            assert!((got_logits[i] - cpu_ref[i]).abs() < 1e-4, "full diff V={vocab} M={m} most={most}");
                        }
                    } else {
                        let tiles = decode_survived_tiles(&surv_all[..1 + nt as usize]).expect("compact list");
                        assert!(tiles.len() <= nt as usize);
                        // When mask == 0, row 0 is all-zero -> all `nt` tiles must survive!
                        if mask == 0 {
                            assert_eq!(tiles.len(), nt as usize, "zero row 0 should force all {nt} tiles to survive (V={vocab} M={m})");
                        }
                        let cfg = SampleCfg { temp: 0.7, top_k: most, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
                        for r in 0..m as usize {
                            if mask != 0 && ((mask >> r) & 1) == 0 { continue; }
                            let want_am = top_k_sorted(&cpu_ref[r * vocab..(r + 1) * vocab], 1)[0].0;
                            assert_eq!(got_am[r], want_am, "argmax mismatch V={vocab} M={m} r={r} most={most} mask=0x{mask:x}");
                            let want = target_distribution(&cpu_ref[r * vocab..(r + 1) * vocab], &cfg);
                            let got = target_distribution_sparse_tiles(&got_logits[r * vocab..(r + 1) * vocab], tiles, 32, vocab, &cfg);
                            assert_eq!(got.0, want.0, "sparse top-k ids mismatch V={vocab} M={m} r={r} most={most} mask=0x{mask:x}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// TDD test for True `5+3` split Pass 1 + Pass 2:
/// 1. Forces >80% of tiles to survive Pass 1 so Pass 2 (`w1` 3-bit residual in-place) runs on >80% of tiles.
/// 2. Passes a **POISONED** `src_codes` buffer (`0x7F` everywhere) when `most > 0` to prove Pass 2 reads
///    ZERO bytes from `src_codes` (pure `w0` + `w1` + `src_params`!), while `most == 0` uses real `src_codes`.
/// 3. Asserts `<= 2e-5` max error against exact CPU `cpu_q8_matmul` across EVERY surviving tile and
///    `0` argmax/top-K flips across `M = 1, 2, 4, 8, 16, 32` and `most = 1, 20, 64` (plus `most = 0`),
///    on non-multiple-of-32 vocabularies `1000` and `4099`.
#[test]
fn split_5plus3_high_survival_exactness_no_src_codes() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let mut rng = Rng(0x5353_5353_CAFE_BEEF);
    let k = 2048usize;
    let nb = k / 32;

    for &vocab in &[1000usize, 4099usize] {
        let nt = n_tiles(vocab as u32) as usize;
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes {
            *c = rng.i8_range();
        }
        // Extreme int8 codes in row 0.
        for e in 0..32 {
            codes[e] = [-128i8, -127, -16, -8, -1, 0, 1, 7, 8, 15, 126, 127][e % 12];
        }
        for p in &mut params {
            *p = f16::from_f32(rng.f32_sym(0.00025)).to_bits();
        }
        let mut x_f32 = vec![0.0f32; 32 * k];
        for v in &mut x_f32 {
            *v = rng.f32_sym(1.5);
        }
        let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);

        // Give ~88% of tiles a high enough dot product with row 0 (just below rank-0 top-1)
        // at realistic LLM logit scale (~20-35) so >80% of tiles genuinely survive Pass 1 even at `most = 1`
        // and execute Pass 2 (`5+3` in-place residual).
        let surv_tiles = (nt * 88) / 100;
        for tile in 0..surv_tiles {
            let r = tile * 32 + (tile % 32);
            if r >= vocab {
                continue;
            }
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(0.000215).to_bits();
                for e in 0..32 {
                    // Mix aligned signal with non-zero random low 3 bits so w1 residual is heavily exercised!
                    let base = i32::from(act_q8[b * 32 + e]);
                    let jitter = (rng.next() % 7) as i32 - 3;
                    codes[r * k + b * 32 + e] = (base + jitter).clamp(-128, 127) as i8;
                }
            }
        }
        // Plant clear top-64 tokens for each row t so top-K order is well-separated (no accidental near-tie flips).
        for t in 0..32 {
            for rank in 0..64 {
                let r = (rank * 13 + t * 3 + 1) % vocab;
                let gain = 0.00022 * (1.0 - rank as f32 * 0.003);
                for b in 0..nb {
                    params[r * nb + b] = f16::from_f32(gain).to_bits();
                    for e in 0..32 {
                        let base = i32::from(act_q8[t * k + b * 32 + e]);
                        let jitter = (rng.next() % 7) as i32 - 3;
                        codes[r * k + b * 32 + e] = (base + jitter).clamp(-128, 127) as i8;
                    }
                }
            }
        }

        let b_codes = upload(&gpu, &codes);
        let poison_codes = vec![127i8; vocab * k];
        let b_codes_poison = upload(&gpu, &poison_codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
        let b_act_q8 = upload(&gpu, &act_q8);
        let b_act_sa = upload(&gpu, &act_sa);
        let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 32);

        for &m in &[1u32, 2, 4, 8, 16, 32] {
            // 1. Full path (`most = 0`) uses real `src_codes`.
            let (am_f, lg_f, surv_f, tot_f) = run_split_lm(
                &gpu, &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                vocab as u32, k as u32, m, 4, 0, true, false,
            )?;
            assert_eq!(surv_f, tot_f);
            let mut max_full_err = 0.0f32;
            for i in 0..(m as usize * vocab) {
                max_full_err = max_full_err.max((lg_f[i] - cpu_ref[i]).abs());
            }
            assert!(max_full_err <= 2e-5, "most=0 CPU err={max_full_err:.3e} V={vocab} M={m}");

            // 2. Ranked `most = 1, 20, 64` with **POISONED** `src_codes`!
            for &most in &[1u32, 20, 64] {
                let (am_r, lg_r, survived, total) = run_split_lm(
                    &gpu, &b_w0, &b_w1, &b_codes_poison, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                    vocab as u32, k as u32, m, 4, most, true, false,
                )?;
                let surv_frac = survived as f64 / total.max(1) as f64;
                assert!(
                    surv_frac > 0.80,
                    "expected >80% tile survival to heavily exercise 5+3 Pass 2, got {:.1}% ({survived}/{total}) V={vocab} M={m} most={most}",
                    surv_frac * 100.0
                );
                assert_eq!(am_r, am_f, "5+3 argmax mismatch V={vocab} M={m} most={most}");
                let mut max_surv_err = 0.0f32;
                for t in 0..m as usize {
                    for c in 0..vocab {
                        let v = lg_r[t * vocab + c];
                        if v.is_finite() {
                            max_surv_err = max_surv_err.max((v - cpu_ref[t * vocab + c]).abs());
                        }
                    }
                    let want_top = top_k_sorted(&cpu_ref[t * vocab..(t + 1) * vocab], most as usize);
                    let got_top = top_k_sorted(&lg_r[t * vocab..(t + 1) * vocab], most as usize);
                    assert_top_k_close(
                        &got_top,
                        &want_top,
                        2e-5,
                        &format!("5+3 high-surv V={vocab} M={m} most={most} t={t}"),
                    );
                }
                assert!(
                    max_surv_err <= 2e-5,
                    "5+3 surviving-tile max error vs CPU {max_surv_err:.3e} > 2e-5 (V={vocab} M={m} most={most})"
                );
            }
        }
    }
    Ok(())
}

/// Isolated A/B benchmark at `V = 248_320, K = 2048` comparing true `5+3` ranked (`most = 1`, `most = 20`)
/// against single-pass full 8-bit (`most = 0`) across `M = 1, 8, 16` at realistic, ~50%, and ~85% survival.
/// Alternates A/B/A/B (5 runs each) and reports median + [min..max] range.
#[test]
fn split_5plus3_bench_248k_survival_sweep() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 248_320usize;
    let k = 2048usize;
    let nb = k / 32;
    let nt = n_tiles(vocab as u32);
    let mut rng = Rng(0x2026_1228_5353);

    // Base random background pool.
    let pool_rows = 4096usize;
    let mut pool_c = vec![0i8; pool_rows * k];
    let mut pool_p = vec![0u16; pool_rows * nb];
    for c in &mut pool_c {
        *c = ((rng.next() % 161) as i32 - 80) as i8;
    }
    for p in &mut pool_p {
        *p = f16::from_f32(0.00055).to_bits();
    }

    let mut x_f32 = vec![0.0f32; 24 * k];
    for v in &mut x_f32 {
        *v = rng.f32_sym(1.7);
    }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 24, k);
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let ranked = gpu.alloc(ranked_rows_bytes(24))?;
    let sum_a = gpu.alloc(sum_a_bytes(24, k as u32))?;
    let out_logits = gpu.alloc_readback((24 * vocab * 4) as u64)?;
    let out_am = gpu.alloc(tile_am_bytes(24, vocab as u32))?;
    let out_argmax = gpu.alloc_readback(24 * 4)?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(&gpu, &[0u32; 4]);
    let survived_buf = gpu.alloc_readback(survived_tiles_bytes(vocab as u32))?;
    let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    let time_once = |rec: &vk::RecordedCmd| -> Result<f64> {
        let mut ts = Vec::with_capacity(7);
        for _ in 0..7 {
            ts.push(gpu.submit_recorded(rec)? * 1e3);
        }
        ts.sort_by(f64::total_cmp);
        Ok(ts[3])
    };
    let stats_str = |vals: &[f64]| -> (f64, String) {
        let mut s = vals.to_vec();
        s.sort_by(f64::total_cmp);
        let med = s[s.len() / 2];
        (med, format!("{med:.3}ms [{:.3}..{:.3}]", s[0], s[s.len() - 1]))
    };

    eprintln!("\n=== True 5+3 Split vs Full 8-bit A/B Sweep (V=248,320, K=2048, splits=4, 5x A/B) ===");
    for &(regime, boost_frac) in &[("realistic", 0.0f64), ("~50%-surv", 0.50f64), ("~85%-surv", 0.85f64)] {
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for r in 0..vocab {
            let pr = r % pool_rows;
            codes[r * k..(r + 1) * k].copy_from_slice(&pool_c[pr * k..(pr + 1) * k]);
            params[r * nb..(r + 1) * nb].copy_from_slice(&pool_p[pr * nb..(pr + 1) * nb]);
        }
        // Boost `boost_frac` of tiles so one column per boosted tile has Pass-1 upper bound slightly above top-20 floor
        // (`logit ~ 74.0`, `bound ~ 76.3 > 75.0`) while true logit stays below rank-19 (`~75.0`),
        // deterministically exercising Pass 2 on ~50% / ~85% of tiles!
        let n_boost = ((nt as f64) * boost_frac) as usize;
        for tile in 0..n_boost {
            let r = tile * 32;
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(0.000502).to_bits();
                for e in 0..32 {
                    codes[r * k + b * 32 + e] = act_q8[b * 32 + e];
                }
            }
        }
        // Plant peaked top-20 tokens in tiles 0..20 for each row (`rank=19 => d=0.0005088`, `logit ~ 75.0`).
        for t in 0..24 {
            for rank in 0..20 {
                let r = rank * 32 + 1 + t;
                let d = 0.00060 * (1.0 - rank as f32 * 0.008);
                for b in 0..nb {
                    params[r * nb + b] = f16::from_f32(d).to_bits();
                    for e in 0..32 {
                        codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                    }
                }
            }
        }

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_w1, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;

        for &m in &[1u32, 8, 16, 20, 24] {
            let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
            let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);
            let p_prep = pipe_rank_rows_compact(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats, &survived_buf)?;
            let p_lm_w = pipe_lm_head_split_nax_compact(
                &gpu, m, 4, true, false,
                &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
                &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
            )?;
            let p_lm_g = pipe_lm_head_split_nax_compact(
                &gpu, m, 4, false, false,
                &b_w0, &b_w1, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a,
                &ranked, &out_logits, &out_am, &cfg_stats, &survived_buf,
            )?;
            let pc_f = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 0, flags: 0 };
            let pc_20 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 20, flags: 1 };
            let pc_1 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 1, flags: 1 };

            let rec_full = gpu.record_items(&[
                Item::Dispatch2(&p_lm_w, bytemuck::bytes_of(&pc_f), nt, 1, false),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let rec_20 = gpu.record_items(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_lm_w, bytemuck::bytes_of(&pc_20), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let rec_1 = gpu.record_items(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_lm_g, bytemuck::bytes_of(&pc_1), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;

            // Warmup + measure survival %
            gpu.submit_recorded(&rec_full)?;
            gpu.submit_recorded(&rec_20)?;
            let st20 = read::<u32>(&gpu, &cfg_stats, 4);
            let surv20 = 100.0 * st20[2] as f64 / st20[3].max(1) as f64;
            if boost_frac > 0.0 {
                assert!(
                    surv20 >= boost_frac * 100.0 - 5.0 && surv20 <= boost_frac * 100.0 + 10.0,
                    "{regime} M={m}: expected survival near {:.0}%, got {surv20:.1}%",
                    boost_frac * 100.0
                );
            }
            gpu.submit_recorded(&rec_1)?;
            let st1 = read::<u32>(&gpu, &cfg_stats, 4);
            let surv1 = 100.0 * st1[2] as f64 / st1[3].max(1) as f64;

            let (mut t_full, mut t_20, mut t_1) = (Vec::with_capacity(5), Vec::with_capacity(5), Vec::with_capacity(5));
            for _ in 0..5 {
                t_full.push(time_once(&rec_full)?);
                t_20.push(time_once(&rec_20)?);
                if regime == "realistic" {
                    t_1.push(time_once(&rec_1)?);
                }
            }
            let (mf, sf) = stats_str(&t_full);
            let (m20, s20) = stats_str(&t_20);
            if regime == "realistic" {
                let (m1, s1) = stats_str(&t_1);
                eprintln!(
                    "{regime:9} M={m:2} | full={sf} | 5+3 k=1={s1} (surv={surv1:4.1}%, {:.2}x) | 5+3 k=20={s20} (surv={surv20:4.1}%, {:.2}x)",
                    mf / m1,
                    mf / m20,
                );
            } else {
                eprintln!(
                    "{regime:9} M={m:2} | full={sf} | 5+3 k=20={s20} (surv={surv20:4.1}%, {:.2}x)",
                    mf / m20,
                );
            }
        }
    }
    Ok(())
}
