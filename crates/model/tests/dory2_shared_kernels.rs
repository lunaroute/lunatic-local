#![cfg(all(feature = "metal", target_os = "macos"))]

//! Shared Metal kernels at Dory 2.0 4B shapes.
//!
//! Runs the repo's shared kernels (`kernels::qwen4` batched multiply and
//! `Q4_OP_GEMV_BF16`, `kernels::nemotron_h` KV write and attention) at the
//! real and toy Dory shapes, each against a plain f32 CPU loop on seeded
//! random data. Weights are BF16 widened exactly to f32 on the CPU. "Relative
//! error" below is max |gpu - cpu| over a case divided by the rms of the CPU
//! outputs of that case.
//!
//! DECISION. Figures are measured on an Apple M4 Max with this file's seeds,
//! worst case per shape over the batch sizes each test runs.
//!
//! Decode multiply: the shared `Q4_OP_GEMV_BF16`. It is f32 throughout.
//! Worst relative error 2.5e-6 (12288 -> 3072, batch 4); every real and toy
//! shape at batch 1 and 4 is at or below that.
//!
//! Prefill multiply: the shared batched multiply (`pipe_q4_mm_acc`, BF16
//! weights, f32 activation buffer, f32 output, 64x64 tile), kept for
//! prefill by Task 5 Step 6 (below). Every listed shape passes the 2e-3 bound at batch 1, 3, 4, 64 and
//! 512; the worst case per shape is at batch 512:
//!
//! | k -> rows     | rel     |   | k -> rows  | rel     |
//! |---------------|---------|---|------------|---------|
//! | 3072 -> 96    | 8.5e-4  |   | 96 -> 16   | 8.7e-4  |
//! | 3072 -> 288   | 1.10e-3 |   | 96 -> 24   | 8.3e-4  |
//! | 3072 -> 512   | 9.1e-4  |   | 96 -> 48   | 9.6e-4  |
//! | 3072 -> 1024  | 1.06e-3 |   | 96 -> 72   | 9.3e-4  |
//! | 3072 -> 1536  | 1.02e-3 |   | 96 -> 96   | 1.03e-3 |
//! | 3072 -> 3072  | 1.00e-3 |   | 96 -> 192  | 9.9e-4  |
//! | 3072 -> 9216  | 1.03e-3 |   | 96 -> 288  | 1.17e-3 |
//! | 3072 -> 12288 | 1.12e-3 |   | 96 -> 32   | 1.12e-3 |
//! | 12288 -> 3072 | 1.04e-3 |   | 192 -> 96  | 1.01e-3 |
//! | 3072 -> 256   | 9.6e-4  |   | 32 -> 96   | 1.14e-3 |
//! | 256 -> 3072   | 1.18e-3 |   |            |         |
//!
//! The whole error is the kernel staging both operands as 16-bit floats:
//! against a CPU reference whose activations are rounded to f16 first, the
//! GPU agrees to 1.7e-5 or better at every shape and batch. So prefill
//! differs from decode by about 1e-3 of rms per multiply.
//!
//! Task 5 Step 6 (`dory2_real.rs`, `dory2_cpu_half_prefill_within_tolerance`):
//! the CPU reference with every batched multiply's operands rounded to f16
//! stays within the Step 5 tolerances (0.005), so prefill keeps this shared
//! multiply and Task 7 adds no private f32 one. Over all 48 generated steps:
//! on the 900-token chat case the chosen token's logprob differs from the
//! f32 CPU by at most 7.5e-4 at 1 loop and 4.0e-4 at 4 loops, with the same
//! argmax at every step; on the raw case it is within 1.7e-3 of llama.cpp.
//! The chat case is not held to llama.cpp's logprobs: its prefill stages
//! activations as bfloat, and the f32 CPU is itself 0.019 from them there.
//!
//! Operand limit: an activation of 65504.0 (the f16 maximum) gives a correct
//! result (relative error 4.3e-6); an activation of 70000.0 turns every
//! output of that token non-finite (96 of 96 at 3072 -> 96), while the other
//! tokens in the batch are unaffected. Any private op that feeds this
//! multiply, `relu^2` in particular, must clamp to +-65504.
//!
//! Attention: the shared KV write and `nemotron_h_attn` for both decode and
//! prefill, causal, no positions, one cache per layer slot. Max abs diff
//! against an f32 CPU attention over the f16-rounded cache:
//! 24/8 heads x 128: prefill (7 tokens) 1.13e-3, decode (1 token) 7.2e-7;
//! 6/2 heads x 16: prefill 1.27e-3, decode 3.0e-7. The prefill path stages
//! queries and probabilities as f16 and writes f16 output; decode is f32.
//!
//! Not covered: the 3072 -> 131072 output projection (same kernels, rows are
//! free in both), and decode batches above 4.

use half::{bf16, f16};
use kernels::nemotron_h::{nh_op_push, pipe_nh_attn, pipe_nh_op, PcNhAttn, NH_OP_KV_WRITE};
use kernels::qwen4::{pipe_q4_mm_acc, pipe_q4_op, q4_op_push, PcQ4Mm, Q4_MM_BF16, Q4_OP_GEMV_BF16};
use vk::{Buf, Gpu, Item};

/// Real shapes `(k, rows)`: every projection from the 3072-wide hidden state,
/// `ffn_down`, and the loop adapter down / up.
const REAL_SHAPES: &[(usize, usize)] = &[
    (3072, 96),
    (3072, 288),
    (3072, 512),
    (3072, 1024),
    (3072, 1536),
    (3072, 3072),
    (3072, 9216),
    (3072, 12288),
    (12288, 3072),
    (3072, 256),
    (256, 3072),
];

/// Toy shapes `(k, rows)`: projections from the 96-wide hidden state, plus
/// the toy's attention K/V and adapter down (96 -> 32), `ffn_down`
/// (192 -> 96) and adapter up (32 -> 96).
const TOY_SHAPES: &[(usize, usize)] = &[
    (96, 16),
    (96, 24),
    (96, 48),
    (96, 72),
    (96, 96),
    (96, 192),
    (96, 288),
    (96, 32),
    (192, 96),
    (32, 96),
];

/// Batch sizes for the prefill multiply check. The prefill tile is 64 wide, so 64 and 65
/// cover a full tile and one row into the next; the engine's 512-token chunk adds only the
/// scalar CPU reference's time (minutes in a debug build) for no new tile shape.
const GEMM_BATCHES: &[usize] = &[1, 3, 4, 64, 65];
const GEMV_BATCHES: &[usize] = &[1, 4];

fn maybe_gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skip: no GPU ({e})");
            None
        }
    }
}

/// SplitMix64: seeded, dependency-free.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// BF16 weights `[rows, k]`: the raw bits to upload and the exact f32 widening.
fn bf16_weights(rng: &mut Rng, rows: usize, k: usize) -> (Vec<u16>, Vec<f32>) {
    let bits: Vec<u16> = (0..rows * k).map(|_| bf16::from_f32(rng.normal() * 0.02).to_bits()).collect();
    let wide = bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    (bits, wide)
}

/// Activations `[n, k]`: unit normal, or `relu(x)^2` of a unit normal for the
/// 12288-wide `ffn_down` input.
fn activations(rng: &mut Rng, n: usize, k: usize) -> Vec<f32> {
    let relu2 = k == 12288;
    (0..n * k)
        .map(|_| {
            let v = rng.normal();
            if relu2 {
                let r = v.max(0.0);
                r * r
            } else {
                v
            }
        })
        .collect()
}

/// Plain f32 CPU reference: `y[t, r] = sum_j w[r, j] * x[t, j]`, out `[n, rows]`.
/// Eight running sums per dot product so the compiler vectorises it; rows are
/// split over four threads.
fn cpu_matmul(w: &[f32], x: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * rows];
    let threads = 4usize;
    let per = rows.div_ceil(threads);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|ti| {
                s.spawn(move || {
                    let r0 = (ti * per).min(rows);
                    let r1 = ((ti + 1) * per).min(rows);
                    let mut out = vec![0.0f32; n * (r1 - r0)];
                    for t in 0..n {
                        let xt = &x[t * k..(t + 1) * k];
                        for r in r0..r1 {
                            let wr = &w[r * k..(r + 1) * k];
                            let mut acc = [0.0f32; 8];
                            for (wc, xc) in wr.chunks_exact(8).zip(xt.chunks_exact(8)) {
                                for i in 0..8 {
                                    acc[i] += wc[i] * xc[i];
                                }
                            }
                            let mut sum: f32 = acc.iter().sum();
                            for j in (k / 8) * 8..k {
                                sum += wr[j] * xt[j];
                            }
                            out[t * (r1 - r0) + (r - r0)] = sum;
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (ti, part) in parts.iter().enumerate() {
        let r0 = (ti * per).min(rows);
        let r1 = ((ti + 1) * per).min(rows);
        let width = r1 - r0;
        for t in 0..n {
            y[t * rows + r0..t * rows + r1].copy_from_slice(&part[t * width..(t + 1) * width]);
        }
    }
    y
}

/// `(max |got - want| / rms(want), number of non-finite outputs)`.
fn rel_err(got: &[f32], want: &[f32]) -> (f32, usize) {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / want.len() as f64).sqrt() as f32;
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (g, w) in got.iter().zip(want) {
        if !g.is_finite() {
            bad += 1;
        } else {
            max_abs = max_abs.max((g - w).abs());
        }
    }
    (max_abs / rms, bad)
}

fn upload(gpu: &Gpu, bytes: &[u8]) -> Buf {
    let b = gpu.alloc(bytes.len().next_multiple_of(16).max(16) as u64).unwrap();
    gpu.write_buf(&b, bytes).unwrap();
    b
}

fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn fill_nan(gpu: &Gpu, b: &Buf, n: usize) {
    gpu.write_buf(b, bytemuck::cast_slice(&vec![f32::NAN; n])).unwrap();
}

/// Shared batched multiply, BF16 weights, f32 activations, f32 output,
/// 64x64 tile (the tile Nemotron-H locks for prefill on Apple GPUs).
fn gpu_gemm(gpu: &Gpu, w: &Buf, x: &Buf, y: &Buf, rows: usize, k: usize, n: usize) {
    let dummy = gpu.alloc(16).unwrap();
    let p = pipe_q4_mm_acc(gpu, Q4_MM_BF16, false, 0, 64, 64, false, w, &dummy, x, y, &dummy, &dummy).unwrap();
    let pc = PcQ4Mm { m: rows as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
    gpu.run_items(
        &[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1, false)],
        1,
    )
    .unwrap();
}

#[test]
fn gemv_exact() {
    let Some(gpu) = maybe_gpu() else { return };
    let dummy = gpu.alloc(16).unwrap();
    let mut rng = Rng(0xD0_2E_0001);
    let mut worst = 0.0f32;
    for &(k, rows) in REAL_SHAPES.iter().chain(TOY_SHAPES) {
        let (bits, w) = bf16_weights(&mut rng, rows, k);
        let bw = upload(&gpu, bytemuck::cast_slice(&bits));
        let mmax = *GEMV_BATCHES.iter().max().unwrap();
        let x = activations(&mut rng, mmax, k);
        let bx = upload(&gpu, bytemuck::cast_slice(&x));
        let by = gpu.alloc((mmax * rows * 4) as u64).unwrap();
        let want_all = cpu_matmul(&w, &x, rows, k, mmax);
        // Same row-strategy rule as the Nemotron-H / Qwen engines.
        let one_row = rows <= 256 && k >= 1024;
        for &m in GEMV_BATCHES {
            fill_nan(&gpu, &by, mmax * rows);
            let p = pipe_q4_op(&gpu, Q4_OP_GEMV_BF16, m as u32, &bw, &bx, &by, &dummy, &dummy, &dummy).unwrap();
            let push = q4_op_push(Q4_OP_GEMV_BF16, rows as u32, k as u32, one_row as u32, 0, 0, 0.0, 0.0);
            let gx = if one_row { rows as u32 } else { (rows as u32).div_ceil(8) };
            gpu.run_items(&[Item::Dispatch2(&p, &push, gx, 1, false)], 1).unwrap();
            let got = read_f32(&gpu, &by, m * rows);
            let (rel, bad) = rel_err(&got, &want_all[..m * rows]);
            eprintln!("gemv_exact {k:>5} -> {rows:>5}  batch {m}  rel {rel:.3e}  non-finite {bad}");
            assert_eq!(bad, 0, "gemv {k}->{rows} batch {m}: {bad} non-finite outputs");
            assert!(rel <= 1e-4, "gemv {k}->{rows} batch {m}: rel {rel:e} > 1e-4");
            worst = worst.max(rel);
        }
    }
    eprintln!("gemv_exact worst rel {worst:.3e}");
}

#[test]
fn gemm_prefill() {
    let Some(gpu) = maybe_gpu() else { return };
    if !gpu.coopmat.supported {
        eprintln!("skip: no simdgroup-matrix support (LUNATIC_WMMA=0 or pre-Apple7 GPU)");
        return;
    }
    let mut rng = Rng(0xD0_2E_0002);
    let nmax = *GEMM_BATCHES.iter().max().unwrap();
    let mut worst = 0.0f32;
    for &(k, rows) in REAL_SHAPES.iter().chain(TOY_SHAPES) {
        let (bits, w) = bf16_weights(&mut rng, rows, k);
        let bw = upload(&gpu, bytemuck::cast_slice(&bits));
        let x = activations(&mut rng, nmax, k);
        let bx = upload(&gpu, bytemuck::cast_slice(&x));
        let by = gpu.alloc((nmax * rows * 4) as u64).unwrap();
        // Each (row, token) result is independent of the rest of the batch, so
        // one reference over `nmax` tokens serves every batch size.
        let want_all = cpu_matmul(&w, &x, rows, k, nmax);
        // Second reference with the activations rounded to f16 first: if the
        // GPU matches it closely, the error against the f32 reference is the
        // kernel's 16-bit operand staging and nothing else.
        let x16: Vec<f32> = x.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let want16_all = cpu_matmul(&w, &x16, rows, k, nmax);
        let mut shape_worst = 0.0f32;
        for &n in GEMM_BATCHES {
            fill_nan(&gpu, &by, nmax * rows);
            gpu_gemm(&gpu, &bw, &bx, &by, rows, k, n);
            let got = read_f32(&gpu, &by, n * rows);
            let (rel, bad) = rel_err(&got, &want_all[..n * rows]);
            let (rel16, _) = rel_err(&got, &want16_all[..n * rows]);
            eprintln!("gemm_prefill {k:>5} -> {rows:>5}  batch {n:>3}  rel {rel:.3e}  rel vs f16-rounded input {rel16:.3e}  non-finite {bad}");
            assert_eq!(bad, 0, "gemm {k}->{rows} batch {n}: {bad} non-finite outputs");
            assert!(rel <= 2e-3, "gemm {k}->{rows} batch {n}: rel {rel:e} > 2e-3");
            assert!(rel16 <= 1e-4, "gemm {k}->{rows} batch {n}: rel vs f16-rounded input {rel16:e} > 1e-4");
            shape_worst = shape_worst.max(rel);
        }
        eprintln!("gemm_prefill {k:>5} -> {rows:>5}  worst rel {shape_worst:.3e}");
        worst = worst.max(shape_worst);
    }
    eprintln!("gemm_prefill worst rel {worst:.3e}");
}

#[test]
fn gemm_overflow() {
    let Some(gpu) = maybe_gpu() else { return };
    if !gpu.coopmat.supported {
        eprintln!("skip: no simdgroup-matrix support (LUNATIC_WMMA=0 or pre-Apple7 GPU)");
        return;
    }
    let (k, rows, n) = (3072usize, 96usize, 4usize);
    let mut rng = Rng(0xD0_2E_0003);
    let (bits, w) = bf16_weights(&mut rng, rows, k);
    let bw = upload(&gpu, bytemuck::cast_slice(&bits));
    let by = gpu.alloc((n * rows * 4) as u64).unwrap();
    let base = activations(&mut rng, n, k);
    let hot_tok = 1usize;
    let hot = hot_tok * k + 1234;

    for (value, expect_ok) in [(65504.0f32, true), (70000.0f32, false)] {
        let mut x = base.clone();
        x[hot] = value;
        let bx = upload(&gpu, bytemuck::cast_slice(&x));
        fill_nan(&gpu, &by, n * rows);
        gpu_gemm(&gpu, &bw, &bx, &by, rows, k, n);
        let got = read_f32(&gpu, &by, n * rows);
        let want = cpu_matmul(&w, &x, rows, k, n);
        let hot_got = &got[hot_tok * rows..(hot_tok + 1) * rows];
        let hot_want = &want[hot_tok * rows..(hot_tok + 1) * rows];
        let non_finite = hot_got.iter().filter(|v| !v.is_finite()).count();
        let off_10pct = hot_got
            .iter()
            .zip(hot_want)
            .filter(|(g, w)| g.is_finite() && (*g - *w).abs() > 0.1 * w.abs())
            .count();
        let (rel_hot, _) = rel_err(hot_got, hot_want);
        eprintln!(
            "gemm_overflow input {value}: hot token {non_finite}/{rows} non-finite, {off_10pct} finite but >10% off, rel(finite) {rel_hot:.3e}"
        );
        // Tokens without the large input are unaffected either way.
        for t in (0..n).filter(|&t| t != hot_tok) {
            let (rel, bad) = rel_err(&got[t * rows..(t + 1) * rows], &want[t * rows..(t + 1) * rows]);
            assert_eq!(bad, 0, "input {value}: token {t} has non-finite outputs");
            assert!(rel <= 2e-3, "input {value}: token {t} rel {rel:e}");
        }
        if expect_ok {
            assert_eq!(non_finite, 0, "65504 (f16 max) must survive the operand conversion");
            assert!(rel_hot <= 2e-3, "65504 input: rel {rel_hot:e}");
        } else {
            assert_eq!(
                non_finite + off_10pct,
                rows,
                "70000 input: every output of the hot token should be non-finite or >10% off"
            );
        }
    }
}

/// Run the shared KV write, prefill attention (7 tokens) and decode attention
/// (1 token) for one head configuration, with two caches addressed by layer
/// slot. Returns the worst `(prefill, decode)` max abs diff over both slots.
fn attention_case(gpu: &Gpu, n_head: usize, n_kv: usize, hd: usize, rng: &mut Rng) -> (f32, f32) {
    const GQA: usize = 3; // Dory: query head h reads KV head h / 3.
    assert_eq!(n_head, n_kv * GQA);
    const CHUNK: usize = 7;
    const SPLIT_K: u32 = 8;
    let ctx = 64usize; // positions per cache slot
    let n_slots = 2usize;
    // Slot 0 prefills from position 0; slot 1 has 37 earlier tokens, so its
    // prefill reads a prefix span and starts off a 32-key boundary.
    let prefix = [0usize, 37];
    let scale = 1.0 / (hd as f32).sqrt();
    let dummy = gpu.alloc(16).unwrap();

    let slot_words = 2 * n_kv * hd / 2;
    let cache = gpu.alloc((n_slots * ctx * slot_words * 4) as u64).unwrap();
    gpu.write_buf(&cache, &vec![0u8; n_slots * ctx * slot_words * 4]).unwrap();

    // Per slot: K, V for every position up to and including the decode token.
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    for s in 0..n_slots {
        let len = prefix[s] + CHUNK + 1;
        let k: Vec<f32> = (0..len * n_kv * hd).map(|_| rng.normal()).collect();
        let v: Vec<f32> = (0..len * n_kv * hd).map(|_| rng.normal()).collect();
        let bk = upload(gpu, bytemuck::cast_slice(&k));
        let bv = upload(gpu, bytemuck::cast_slice(&v));
        let frame = upload(gpu, bytemuck::cast_slice(&[0u32]));
        let p = pipe_nh_op(gpu, NH_OP_KV_WRITE, [&bk, &bv, &cache, &frame, &dummy, &dummy, &dummy, &dummy]).unwrap();
        let push = nh_op_push(NH_OP_KV_WRITE, s as u32, ctx as u32, n_kv as u32, hd as u32, 0, 0.0, 0.0);
        gpu.run_items(&[Item::Dispatch2(&p, bytemuck::cast_slice(&push), n_kv as u32, len as u32, false)], 1).unwrap();
        ks.push(k);
        vs.push(v);
    }

    // CPU reference: causal softmax attention over the f16-rounded cache
    // (KV is stored as f16 by design), no positional encoding.
    let r16 = |x: f32| f16::from_f32(x).to_f32();
    let cpu_attn = |s: usize, q: &[f32], pos: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n_head * hd];
        for h in 0..n_head {
            let kvh = h / GQA;
            let qh = &q[h * hd..(h + 1) * hd];
            let scores: Vec<f32> = (0..=pos)
                .map(|j| {
                    let kj = &ks[s][(j * n_kv + kvh) * hd..(j * n_kv + kvh + 1) * hd];
                    scale * qh.iter().zip(kj).map(|(a, b)| a * r16(*b)).sum::<f32>()
                })
                .collect();
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = scores.iter().map(|x| (x - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            for (j, ej) in e.iter().enumerate() {
                let vj = &vs[s][(j * n_kv + kvh) * hd..(j * n_kv + kvh + 1) * hd];
                for d in 0..hd {
                    out[h * hd + d] += ej / z * r16(vj[d]);
                }
            }
        }
        out
    };

    let mut worst_pf = 0.0f32;
    let mut worst_dec = 0.0f32;
    for s in 0..n_slots {
        let p0 = prefix[s];

        // Prefill: 7 query tokens at positions p0..p0+7, segment
        // [q_start, q_end, prefix_begin, prefix_end, chunk_begin, chunk_end, pos0, 0].
        let q: Vec<f32> = (0..CHUNK * n_head * hd).map(|_| rng.normal()).collect();
        let bq = upload(gpu, bytemuck::cast_slice(&q));
        let bout = gpu.alloc((CHUNK * n_head * hd * 2) as u64).unwrap();
        gpu.write_buf(&bout, &vec![0xFFu8; CHUNK * n_head * hd * 2]).unwrap(); // f16 NaN
        let seg = [0u32, CHUNK as u32, 0, p0 as u32, p0 as u32, (p0 + CHUNK) as u32, p0 as u32, 0];
        let bseg = upload(gpu, bytemuck::cast_slice(&seg));
        let p = pipe_nh_attn(gpu, hd as u32, 2, [&bq, &cache, &bout, &bseg, &dummy]).unwrap();
        let pc = PcNhAttn {
            layer_slot: s as u32,
            kv_len: ctx as u32,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            n_segs_or_m: 1,
            split_k: 1,
            scale,
        };
        gpu.run_items(&[Item::Dispatch3(&p, bytemuck::bytes_of(&pc), (CHUNK as u32).div_ceil(32), n_head as u32, 1, false)], 1)
            .unwrap();
        let mut raw = vec![0u16; CHUNK * n_head * hd];
        gpu.read_buf(&bout, bytemuck::cast_slice_mut(&mut raw)).unwrap();
        let got: Vec<f32> = raw.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let mut max_pf = 0.0f32;
        for i in 0..CHUNK {
            let want = cpu_attn(s, &q[i * n_head * hd..(i + 1) * n_head * hd], p0 + i);
            for (g, w) in got[i * n_head * hd..(i + 1) * n_head * hd].iter().zip(&want) {
                assert!(g.is_finite(), "prefill {n_head}/{n_kv}x{hd} slot {s}: non-finite output");
                max_pf = max_pf.max((g - w).abs());
            }
        }

        // Decode: 1 query token at position p0 + 7 (split-K, then reduce).
        let pos = p0 + CHUNK;
        let qd: Vec<f32> = (0..n_head * hd).map(|_| rng.normal()).collect();
        let bqd = upload(gpu, bytemuck::cast_slice(&qd));
        let frame = upload(gpu, bytemuck::cast_slice(&[pos as u32]));
        let part_o = gpu.alloc(SPLIT_K as u64 * (n_head * hd * 4) as u64).unwrap();
        let part_ml = gpu.alloc(SPLIT_K as u64 * (n_head * 2 * 4) as u64).unwrap();
        let bod = gpu.alloc((n_head * hd * 4) as u64).unwrap();
        fill_nan(gpu, &bod, n_head * hd);
        let p_a0 = pipe_nh_attn(gpu, hd as u32, 0, [&bqd, &cache, &part_o, &part_ml, &frame]).unwrap();
        let p_a1 = pipe_nh_attn(gpu, hd as u32, 1, [&part_o, &part_ml, &bod, &dummy, &dummy]).unwrap();
        let pc = PcNhAttn { split_k: SPLIT_K, ..pc };
        gpu.run_items(
            &[
                Item::Dispatch2(&p_a0, bytemuck::bytes_of(&pc), SPLIT_K, n_kv as u32, false),
                Item::Dispatch2(&p_a1, bytemuck::bytes_of(&pc), n_head as u32, 1, true),
            ],
            1,
        )
        .unwrap();
        let got = read_f32(gpu, &bod, n_head * hd);
        let want = cpu_attn(s, &qd, pos);
        let mut max_dec = 0.0f32;
        for (g, w) in got.iter().zip(&want) {
            assert!(g.is_finite(), "decode {n_head}/{n_kv}x{hd} slot {s}: non-finite output");
            max_dec = max_dec.max((g - w).abs());
        }
        eprintln!(
            "attention_fits {n_head}/{n_kv} x {hd}  slot {s} (prefix {p0})  prefill {CHUNK} tok max abs {max_pf:.3e}  decode 1 tok max abs {max_dec:.3e}"
        );
        worst_pf = worst_pf.max(max_pf);
        worst_dec = worst_dec.max(max_dec);
    }
    (worst_pf, worst_dec)
}

#[test]
fn attention_fits() {
    let Some(gpu) = maybe_gpu() else { return };
    let mut rng = Rng(0xD0_2E_0004);
    for (n_head, n_kv, hd) in [(24usize, 8usize, 128usize), (6, 2, 16)] {
        let (pf, dec) = attention_case(&gpu, n_head, n_kv, hd, &mut rng);
        assert!(pf <= 2e-3, "prefill attention {n_head}/{n_kv}x{hd}: max abs {pf:e} > 2e-3");
        assert!(dec <= 2e-3, "decode attention {n_head}/{n_kv}x{hd}: max abs {dec:e} > 2e-3");
    }
}
