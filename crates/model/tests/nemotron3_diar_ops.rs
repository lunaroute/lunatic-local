//! GPU tests for the Nemotron-3-Diarization native GPU ops (`kernels::nemotron3_diar`),
//! each against a plain-Rust implementation of the reference formula. `L = 381` so no grid
//! dimension divides its threadgroup evenly.
#![cfg(feature = "vulkan")]

use half::f16;
use kernels::nemotron3_diar::*;
use vk::{Buf, Gpu, Item};

const L: usize = 381;

fn try_gpu() -> Option<Gpu> {
    match Gpu::new().and_then(|gpu| {
        #[cfg(not(target_os = "macos"))]
        anyhow::ensure!(
            gpu.supports_asr() && matches!(gpu.props.vendor_id, 0x8086 | 0x1002),
            "requires Intel XMX or AMD RDNA 3/3.5 WMMA"
        );
        Ok(gpu)
    }) {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but Gpu::new() failed: {e}");
            }
            eprintln!("skipping GPU diariser op test: {e}");
            None
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [lo, hi).
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

fn buf_bytes(gpu: &Gpu, bytes: &[u8]) -> Buf {
    let buf = gpu.alloc(bytes.len().max(4) as u64).unwrap();
    if !bytes.is_empty() {
        gpu.write_buf(&buf, bytes).unwrap();
    }
    buf
}
fn buf_f32(gpu: &Gpu, v: &[f32]) -> Buf {
    buf_bytes(gpu, bytemuck::cast_slice(v))
}
fn buf_i32(gpu: &Gpu, v: &[i32]) -> Buf {
    buf_bytes(gpu, bytemuck::cast_slice(v))
}
/// Rounds `v` to f16 and uploads it; returns the buffer and the rounded values as f32.
fn buf_f16(gpu: &Gpu, v: &[f32]) -> (Buf, Vec<f32>) {
    let bits: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let rounded = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    (buf_bytes(gpu, bytemuck::cast_slice(&bits)), rounded)
}
fn buf_zero(gpu: &Gpu, bytes: usize) -> Buf {
    buf_bytes(gpu, &vec![0u8; bytes])
}
fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut out)).unwrap();
    out
}
fn read_f16(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut bits)).unwrap();
    bits.into_iter().map(|x| f16::from_bits(x).to_f32()).collect()
}
fn run(gpu: &Gpu, pipe: &vk::Pipe, push: &[u8], g: (u32, u32, u32)) {
    let cmd = gpu.record_items(&[Item::Dispatch3(pipe, push, g.0, g.1, g.2, false)]).unwrap();
    gpu.submit_recorded(&cmd).unwrap();
}
fn max_abs(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max)
}

/// Largest amount by which |got - want| exceeds half an f16 ulp of `want`: an f16 output
/// rounded from a correct f32 value exceeds it by no more than the f32 computation error.
fn f16_excess(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let ay = y.abs();
            let ulp = if ay >= 2f64.powi(-14) { 2f64.powi(ay.log2().floor() as i32 - 10) } else { 2f64.powi(-24) };
            (x as f64 - y).abs() - 0.5 * ulp
        })
        .fold(f64::MIN, f64::max)
}

/// erf by its Maclaurin series (|x| <= 3) or continued fraction (|x| > 3), in f64.
fn erf64(x: f64) -> f64 {
    let ax = x.abs();
    let r = if ax <= 3.0 {
        let (mut term, mut sum, mut n) = (ax, ax, 0.0f64);
        loop {
            n += 1.0;
            term *= -ax * ax / n;
            let add = term / (2.0 * n + 1.0);
            sum += add;
            if add.abs() < 1e-17 {
                break;
            }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + 2/(x + ...)))))
        let mut f = ax;
        for k in (1..60).rev() {
            f = ax + (k as f64 / 2.0) / f;
        }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f)
    };
    if x < 0.0 { -r } else { r }
}

#[test]
fn erf64_sanity() {
    // erf(0.5), erf(1), erf(2), erf(3.5) from tables.
    for (x, want) in [(0.5, 0.520_499_877_813_046_5), (1.0, 0.842_700_792_949_714_9), (2.0, 0.995_322_265_018_952_7), (3.5, 0.999_999_256_901_627_7)] {
        assert!((erf64(x) - want).abs() < 1e-12, "erf({x}) = {} want {want}", erf64(x));
        assert!((erf64(-x) + want).abs() < 1e-12);
    }
}

#[test]
fn gather_ln_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const D: usize = 512;
    let n_enc = 500;
    let mut rng = Rng(1);
    let embeds = rng.vec(n_enc * D, -2.0, 2.0);
    let silence = rng.vec(D, -1.0, 1.0);
    let ln_w = rng.vec(D, 0.5, 1.5);
    let ln_b = rng.vec(D, -0.5, 0.5);
    let src: Vec<i32> = (0..L)
        .map(|i| if i % 7 == 3 { -1 } else { (rng.next_u64() % n_enc as u64) as i32 })
        .collect();
    assert!(src.iter().any(|&s| s < 0) && src.iter().any(|&s| s >= 0));
    let eps = 1e-5f32;

    let (b_e, b_s, b_src, b_w, b_b) =
        (buf_f32(&gpu, &embeds), buf_f32(&gpu, &silence), buf_i32(&gpu, &src), buf_f32(&gpu, &ln_w), buf_f32(&gpu, &ln_b));
    let b_h = buf_zero(&gpu, L * D * 4);
    let dummy = buf_zero(&gpu, 4);
    let pipe = pipe_diar_op(&gpu, DIAR_OP_GATHER_LN, DIAR_WG_GATHER_LN, &b_e, &b_s, &b_src, &b_w, &b_b, &b_h, &dummy).unwrap();
    run(&gpu, &pipe, &diar_push(L as u32, D as u32, 0, 0, 0, 0, eps, 0.0), (L as u32, 1, 1));
    let got = read_f32(&gpu, &b_h, L * D);

    let mut want = vec![0f64; L * D];
    for t in 0..L {
        let row: Vec<f64> = if src[t] < 0 {
            silence.iter().map(|&x| x as f64).collect()
        } else {
            embeds[src[t] as usize * D..][..D].iter().map(|&x| x as f64).collect()
        };
        let mean = row.iter().sum::<f64>() / D as f64;
        let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / D as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for i in 0..D {
            want[t * D + i] = (row[i] - mean) * inv * ln_w[i] as f64 + ln_b[i] as f64;
        }
    }
    let err = max_abs(&got, &want);
    println!("gather_ln max abs err {err:.3e}");
    assert!(err <= 1e-5, "gather_ln max abs err {err}");
}

#[test]
fn rope_table_layout() {
    let max_l = 684;
    let t = rope_table(max_l, 64, 10000.0);
    assert_eq!(t.len(), max_l * 32 * 2);
    for &p in &[0usize, 1, 17, 683] {
        for i in 0..32 {
            let inv = 1.0f32 / 10000f32.powf((2 * i) as f32 / 64.0);
            let ang = p as f64 * inv as f64;
            let (c, s) = (t[(p * 32 + i) * 2], t[(p * 32 + i) * 2 + 1]);
            assert!((c as f64 - ang.cos()).abs() < 1e-6 && (s as f64 - ang.sin()).abs() < 1e-6, "p {p} i {i}");
        }
    }
}

#[test]
fn qkv_rope_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const H: usize = 8;
    const DH: usize = 64;
    const D: usize = H * DH;
    let max_l = 684;
    let mut rng = Rng(2);
    let (b_qkv, qkv) = buf_f16(&gpu, &rng.vec(L * 3 * D, -2.0, 2.0));
    let table = rope_table(max_l, DH, 10000.0);
    let b_tab = buf_f32(&gpu, &table);
    let (b_q, b_k, b_v) = (buf_zero(&gpu, H * L * DH * 2), buf_zero(&gpu, H * L * DH * 2), buf_zero(&gpu, H * L * DH * 2));
    let dummy = buf_zero(&gpu, 4);
    let pipe =
        pipe_diar_op(&gpu, DIAR_OP_QKV_ROPE_SPLIT, DIAR_WG_QKV_ROPE_SPLIT, &b_qkv, &b_tab, &b_q, &b_k, &b_v, &dummy, &dummy).unwrap();
    run(&gpu, &pipe, &diar_push(L as u32, H as u32, DH as u32, 0, 0, 0, 0.0, 0.0), (L as u32, 1, 1));
    let (gq, gk, gv) = (read_f16(&gpu, &b_q, H * L * DH), read_f16(&gpu, &b_k, H * L * DH), read_f16(&gpu, &b_v, H * L * DH));

    // Reference: inv_freq in f32 as torch builds it, emb = cat(freqs, freqs),
    // x * cos + rotate_half(x) * sin with rotate_half(x) = cat(-x[32:], x[:32]).
    let inv: Vec<f32> = (0..DH / 2).map(|i| 1.0f32 / 10000f32.powf((2 * i) as f32 / DH as f32)).collect();
    let (mut wq, mut wk, mut wv) = (vec![0f64; H * L * DH], vec![0f64; H * L * DH], vec![0f64; H * L * DH]);
    for t in 0..L {
        let emb: Vec<f64> = (0..DH).map(|d| t as f64 * inv[d % (DH / 2)] as f64).collect();
        for h in 0..H {
            let o = (h * L + t) * DH;
            for (part, out) in [(0usize, &mut wq), (1, &mut wk)] {
                let x: Vec<f64> = qkv[t * 3 * D + part * D + h * DH..][..DH].iter().map(|&v| v as f64).collect();
                let rot: Vec<f64> = (0..DH).map(|d| if d < DH / 2 { -x[d + DH / 2] } else { x[d - DH / 2] }).collect();
                for d in 0..DH {
                    out[o + d] = x[d] * emb[d].cos() + rot[d] * emb[d].sin();
                }
            }
            for d in 0..DH {
                wv[o + d] = qkv[t * 3 * D + 2 * D + h * DH + d] as f64;
            }
        }
    }
    let (eq, ek, ev) = (max_abs(&gq, &wq), max_abs(&gk, &wk), max_abs(&gv, &wv));
    let (xq, xk) = (f16_excess(&gq, &wq), f16_excess(&gk, &wk));
    println!("qkv_rope max abs err q {eq:.3e} k {ek:.3e} v {ev:.3e}; beyond f16 rounding q {xq:.3e} k {xk:.3e}");
    assert!(eq <= 2e-3 && ek <= 2e-3, "rope err q {eq} k {ek}");
    assert!(xq <= 1e-5 && xk <= 1e-5, "rope err beyond f16 rounding q {xq} k {xk}");
    assert_eq!(ev, 0.0, "v must be copied exactly");
}

/// Fused QKV GEMM + head split + RoPE against the plain GEMM + DIAR_OP_QKV_ROPE_SPLIT sequence,
/// bit for bit, for both the short-step (64x64) and long-step (128x128) QKV layouts.
#[cfg(not(target_os = "macos"))]
#[test]
fn fused_qkv_rope_matches_separate() {
    let Some(gpu) = try_gpu() else { return };
    const H: usize = 8;
    const DH: usize = 64;
    const D: usize = H * DH;
    for tokens in [131usize, 684usize] {
        let mut rng = Rng(70 + tokens as u64);
        let (w, _) = buf_f16(&gpu, &rng.vec(3 * D * D, -0.2, 0.2));
        let (x, _) = buf_f16(&gpu, &rng.vec(tokens * D, -1.0, 1.0));
        let table = rope_table(tokens, DH, 10000.0);
        let b_tab = buf_f32(&gpu, &table);
        let lay = diar_mm_layout_for(&gpu, DiarMmRole::Qkv, tokens);
        let grid = if lay.swap {
            ((tokens as u32).div_ceil(lay.bn), ((3 * D) as u32).div_ceil(lay.bm), 1)
        } else {
            (((3 * D) as u32).div_ceil(lay.bm), (tokens as u32).div_ceil(lay.bn), 1)
        };
        let pc = kernels::qwen4::PcQ4Mm { m: (3 * D) as u32, n: tokens as u32, k: D as u32, split_k: 1, hc: 1 };
        let dm = buf_zero(&gpu, 4);
        let n = H * tokens * DH;

        // Separate: plain F16 GEMM into an intermediate buffer, then the split+RoPE op.
        let b_big = buf_zero(&gpu, tokens * 3 * D * 2);
        let (sq, sk, sv) = (buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2));
        let plain = pipe_diar_mm(&gpu, lay, &w, &x, &b_big, &dm, false, None, None, DiarMmMode::Plain).unwrap();
        run(&gpu, &plain, bytemuck::bytes_of(&pc), grid);
        let split = pipe_diar_op(&gpu, DIAR_OP_QKV_ROPE_SPLIT, DIAR_WG_QKV_ROPE_SPLIT, &b_big, &b_tab, &sq, &sk, &sv, &dm, &dm).unwrap();
        run(&gpu, &split, &diar_push(tokens as u32, H as u32, DH as u32, 0, 0, 0, 0.0, 0.0), (tokens as u32, 1, 1));

        // Fused epilogue: Q/K/V written directly from the GEMM.
        let (fq, fk, fv) = (buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2), buf_zero(&gpu, n * 2));
        let fused = pipe_diar_qkv_rope_mm(&gpu, lay, &w, &x, &fq, &fk, &fv, &b_tab, &dm).unwrap();
        run(&gpu, &fused, bytemuck::bytes_of(&pc), grid);

        let bits = |b: &Buf| -> Vec<u16> {
            let mut v = vec![0u16; n];
            gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
            v
        };
        for (name, a, b) in [("Q", fq, sq), ("K", fk, sk), ("V", fv, sv)] {
            let (ba, bb) = (bits(&a), bits(&b));
            let diff = ba.iter().zip(&bb).filter(|(x, y)| x != y).count();
            assert_eq!(diff, 0, "tokens {tokens} {name}: {diff}/{n} F16 values differ from the separate path");
        }
    }
}

#[test]
fn gelu_erf_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const F: usize = 2048;
    let mut rng = Rng(3);
    // Pre-activation x + bias spans [-8, 8).
    let (b_x, x) = buf_f16(&gpu, &rng.vec(L * F, -7.5, 7.5));
    let bias = rng.vec(F, -0.5, 0.5);
    let b_b = buf_f32(&gpu, &bias);
    let dummy = buf_zero(&gpu, 4);
    let pipe = pipe_diar_op(&gpu, DIAR_OP_BIAS_GELU_ERF_F16, DIAR_WG_ELEMENTWISE, &b_x, &b_b, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
    let gx = (F as u32 / 4).div_ceil(DIAR_WG_ELEMENTWISE);
    run(&gpu, &pipe, &diar_push(F as u32, L as u32, 0, 0, 0, 0, 0.0, 0.0), (gx, L as u32, 1));
    let got = read_f16(&gpu, &b_x, L * F);
    let want: Vec<f64> = (0..L * F)
        .map(|i| {
            let v = x[i] as f64 + bias[i % F] as f64;
            0.5 * v * (1.0 + erf64(v / std::f64::consts::SQRT_2))
        })
        .collect();
    let err = max_abs(&got, &want);
    // The abs bound is set by f16 rounding at |y| near 8; the tanh approximation differs from the
    // erf GELU by up to 5.5e-5 at x = -4, which only the rounding-relative check can see.
    let excess = f16_excess(&got, &want);
    println!("gelu_erf max abs err {err:.3e}; beyond f16 rounding {excess:.3e}");
    assert!(err <= 2e-3, "gelu_erf max abs err {err}");
    assert!(excess <= 1e-6, "gelu_erf err beyond f16 rounding {excess}");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn fused_fc1_matches_separate_gelu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(41);
    let (m, n, k) = (256, 131, 512);
    let (w, _) = buf_f16(&gpu, &rng.vec(m * k, -0.2, 0.2));
    let (x, _) = buf_f16(&gpu, &rng.vec(n * k, -1.0, 1.0));
    let bias = buf_f32(&gpu, &rng.vec(m, -0.5, 0.5));
    let y = buf_zero(&gpu, n * m * 2);
    let dm = buf_zero(&gpu, 4);
    let pc = kernels::qwen4::PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
    let lay = diar_mm_layout(&gpu, DiarMmRole::Fc1);
    let grid = if lay.swap {
        ((n as u32).div_ceil(lay.bn), (m as u32).div_ceil(lay.bm), 1)
    } else {
        ((m as u32).div_ceil(lay.bm), (n as u32).div_ceil(lay.bn), 1)
    };
    let gemm = |b: Option<&Buf>| {
        let mode = if b.is_some() { DiarMmMode::GeluBias } else { DiarMmMode::Plain };
        let pipe = pipe_diar_mm(&gpu, lay, &w, &x, &y, &dm, false, b, None, mode).unwrap();
        run(&gpu, &pipe, bytemuck::bytes_of(&pc), grid);
    };
    gemm(None);
    let act = pipe_diar_op(&gpu, DIAR_OP_BIAS_GELU_ERF_F16, DIAR_WG_ELEMENTWISE, &y, &bias, &dm, &dm, &dm, &dm, &dm).unwrap();
    run(&gpu, &act, &diar_push(pc.m, pc.n, 0, 0, 0, 0, 0.0, 0.0), (1, pc.n, 1));
    let separate = read_f16(&gpu, &y, n * m);
    gemm(Some(&bias));
    let fused = read_f16(&gpu, &y, n * m);
    assert!(fused == separate, "fused FC1 differs from separate bias/GELU");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn fused_residual_matches_separate_add() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(42);
    let (m, n, k) = (512usize, 131usize, 512usize);
    let (w, _) = buf_f16(&gpu, &rng.vec(m * k, -0.2, 0.2));
    let (x, _) = buf_f16(&gpu, &rng.vec(n * k, -1.0, 1.0));
    let bias_v = rng.vec(m, -0.5, 0.5);
    let bias = buf_f32(&gpu, &bias_v);
    let h0 = rng.vec(n * m, -2.0, 2.0);
    let h_sep = buf_f32(&gpu, &h0);
    let h_fused = buf_f32(&gpu, &h0);
    let y = buf_zero(&gpu, n * m * 4);
    let dm = buf_zero(&gpu, 4);
    let pc = kernels::qwen4::PcQ4Mm { m: m as u32, n: n as u32, k: k as u32, split_k: 1, hc: 1 };
    let lay = diar_mm_layout(&gpu, DiarMmRole::O);
    let grid = if lay.swap {
        ((n as u32).div_ceil(lay.bn), (m as u32).div_ceil(lay.bm), 1)
    } else {
        ((m as u32).div_ceil(lay.bm), (n as u32).div_ceil(lay.bn), 1)
    };
    // Separate: plain f32 GEMM into y, then h_sep += y + bias via DIAR_OP_LN_SPLITK-style add
    // (reuse the bias+residual formula directly on the CPU).
    let plain = pipe_diar_mm(&gpu, lay, &w, &x, &y, &dm, true, None, None, DiarMmMode::Plain).unwrap();
    run(&gpu, &plain, bytemuck::bytes_of(&pc), grid);
    let yv = read_f32(&gpu, &y, n * m);
    let want: Vec<f32> = (0..n * m).map(|i| h0[i] + bias_v[i % m] + yv[i]).collect();
    // Fused: h_fused holds the residual and is both output and residual input.
    let fused = pipe_diar_mm(
        &gpu,
        lay,
        &w,
        &x,
        &h_fused,
        &dm,
        true,
        Some(&bias),
        Some(&h_fused),
        DiarMmMode::ResidualBias,
    )
    .unwrap();
    run(&gpu, &fused, bytemuck::bytes_of(&pc), grid);
    let got = read_f32(&gpu, &h_fused, n * m);
    let err = max_abs(&got, &want.iter().map(|&v| v as f64).collect::<Vec<_>>());
    println!("fused residual max abs err {err:.3e}");
    assert!(err <= 2e-5, "fused residual err {err}");
    let _ = h_sep;
}

#[test]
fn bias_relu_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(4);
    for (cols, relu) in [(1536usize, 1u32), (192, 0), (512, 1), (512, 0)] {
        let (b_x, x) = buf_f16(&gpu, &rng.vec(L * cols, -2.0, 2.0));
        let bias = rng.vec(cols, -1.0, 1.0);
        let b_b = buf_f32(&gpu, &bias);
        let dummy = buf_zero(&gpu, 4);
        let pipe = pipe_diar_op(&gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &b_x, &b_b, &dummy, &dummy, &dummy, &dummy, &dummy).unwrap();
        let gx = (cols as u32 / 4).div_ceil(DIAR_WG_ELEMENTWISE);
        run(&gpu, &pipe, &diar_push(cols as u32, L as u32, relu, 0, 0, 0, 0.0, 0.0), (gx, L as u32, 1));
        let got = read_f16(&gpu, &b_x, L * cols);
        let want: Vec<f64> = (0..L * cols)
            .map(|i| {
                let v = x[i] as f64 + bias[i % cols] as f64;
                if relu == 1 { v.max(0.0) } else { v }
            })
            .collect();
        let err = max_abs(&got, &want);
        let excess = f16_excess(&got, &want);
        println!("bias_act cols {cols} relu {relu} max abs err {err:.3e}; beyond f16 rounding {excess:.3e}");
        // Output is f16: within half an f16 ulp, which is under 1e-3 at |v| < 4.
        assert!(err <= 1e-3, "bias_act cols {cols} relu {relu} err {err}");
        assert!(excess <= 1e-6, "bias_act cols {cols} relu {relu} err beyond f16 rounding {excess}");
        if relu == 1 {
            assert!(got.iter().all(|&v| v >= 0.0));
        } else {
            assert!(got.iter().any(|&v| v < 0.0));
        }
    }
}

#[test]
fn head_out_matches_cpu() {
    let Some(gpu) = try_gpu() else { return };
    const HD: usize = 192;
    const S: usize = 8;
    let rows = 8 * L;
    let mut rng = Rng(5);
    let (b_x, x) = buf_f16(&gpu, &rng.vec(rows * HD, -1.0, 1.0));
    let db = rng.vec(HD, -0.3, 0.3);
    let w = rng.vec(S * HD, -0.2, 0.2);
    let ob = rng.vec(S, -0.5, 0.5);
    let (b_db, b_w, b_ob) = (buf_f32(&gpu, &db), buf_f32(&gpu, &w), buf_f32(&gpu, &ob));
    let (b_lg, b_pr) = (buf_zero(&gpu, rows * S * 4), buf_zero(&gpu, L * S * 4));
    let dummy = buf_zero(&gpu, 4);
    let pipe = pipe_diar_op(&gpu, DIAR_OP_HEAD_OUT, DIAR_WG_HEAD_OUT, &b_x, &b_db, &b_w, &b_ob, &b_lg, &b_pr, &dummy).unwrap();
    run(&gpu, &pipe, &diar_push(L as u32, HD as u32, 0, 0, 0, 0, 0.0, 0.0), (L as u32, 1, 1));
    let lg = read_f32(&gpu, &b_lg, rows * S);
    let pr = read_f32(&gpu, &b_pr, L * S);

    let mut want_lg = vec![0f64; rows * S];
    for r in 0..rows {
        for j in 0..S {
            let mut acc = ob[j] as f64;
            for k in 0..HD {
                acc += (x[r * HD + k] as f64 + db[k] as f64).max(0.0) * w[j * HD + k] as f64;
            }
            want_lg[r * S + j] = acc;
        }
    }
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut want_pr = vec![0f64; L * S];
    let mut pr_from_gpu_logits = vec![0f64; L * S];
    for t in 0..L {
        for j in 0..S {
            want_pr[t * S + j] = (0..8).map(|s| sig(want_lg[(8 * t + s) * S + j])).sum::<f64>() / 8.0;
            pr_from_gpu_logits[t * S + j] = (0..8).map(|s| sig(lg[(8 * t + s) * S + j] as f64)).sum::<f64>() / 8.0;
        }
    }
    let (el, ep, ep_ref) = (max_abs(&lg, &want_lg), max_abs(&pr, &pr_from_gpu_logits), max_abs(&pr, &want_pr));
    println!("head_out logits10 max abs err {el:.3e}; probs80 vs mean sigmoid(gpu logits) {ep:.3e}, vs cpu {ep_ref:.3e}");
    assert!(el <= 2e-3, "logits10 err {el}");
    assert!(ep <= 1e-4, "probs80 err {ep}");
    assert!(ep_ref <= 1e-4, "probs80 vs cpu err {ep_ref}");
}

/// Whisper's encoder FlashAttention with the optional key count in push a3 (0 = all T keys,
/// otherwise keys at index >= a3 are excluded), as the diariser uses it for the padded last frame.
/// Q, K, V f16 `[H, T, 64]`, output f16 `[T, H*64]`.
#[test]
fn enc_attn_key_count() {
    use kernels::whisper::whisp_push;
    const H: usize = 2;
    const DH: usize = 64;
    let t = L; // 381: neither the 64-row query tile nor the 32-key tile divides it
    let scale = 1.0f32 / 8.0;
    let Some(gpu) = try_gpu() else { return };
    let mut rng = Rng(6);
    // Queries lean positive and the last key is a large constant, so that key dominates every
    // query's softmax: leaving it in or out changes the output far beyond f16 rounding.
    let qv = rng.vec(H * t * DH, -0.5, 1.0);
    let mut kv = rng.vec(H * t * DH, -1.0, 1.0);
    let mut vv = rng.vec(H * t * DH, -1.0, 1.0);
    for h in 0..H {
        for d in 0..DH {
            kv[(h * t + t - 1) * DH + d] = 1.5;
            vv[(h * t + t - 1) * DH + d] = 3.0;
        }
    }
    let (b_q, q) = buf_f16(&gpu, &qv);
    let (b_k, k) = buf_f16(&gpu, &kv);
    let (b_v, v) = buf_f16(&gpu, &vv);
    let b_o = buf_zero(&gpu, t * H * DH * 2);
    let dummy = buf_zero(&gpu, 4);
    let pipe = pipe_diar_attn(&gpu, &b_q, &b_k, &b_v, &b_o, &dummy).unwrap();
    let out_bits = |a3: u32| -> Vec<u16> {
        gpu.write_buf(&b_o, &vec![0u8; t * H * DH * 2]).unwrap();
        run(&gpu, &pipe, &whisp_push(t as u32, H as u32, 0, a3, 0, 0, scale, 0.0), ((t as u32).div_ceil(diar_attn_rows(&gpu)), H as u32, 1));
        let mut bits = vec![0u16; t * H * DH];
        gpu.read_buf(&b_o, bytemuck::cast_slice_mut(&mut bits)).unwrap();
        bits
    };
    // Plain f64 softmax attention over keys 0..nk.
    let cpu = |nk: usize| -> Vec<f64> {
        let mut o = vec![0f64; t * H * DH];
        for h in 0..H {
            for i in 0..t {
                let qi = &q[(h * t + i) * DH..][..DH];
                let s: Vec<f64> = (0..nk)
                    .map(|j| qi.iter().zip(&k[(h * t + j) * DH..][..DH]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale as f64)
                    .collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..DH {
                    o[i * H * DH + h * DH + d] = (0..nk).map(|j| e[j] * v[(h * t + j) * DH + d] as f64).sum::<f64>() / z;
                }
            }
        }
        o
    };
    let to_f32 = |bits: &[u16]| bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect::<Vec<f32>>();

    let all0 = out_bits(0);
    let all_t = out_bits(t as u32);
    // Regression guard on the shader's key-count select: a3 = 0 and a3 = T take the same path. That
    // Whisper (which passes 0) is unchanged rests on the a3 = 0 loop bound being T and on the
    // all-keys check against the CPU attention below, not on this equality.
    assert_eq!(all0, all_t, "a3 = 0 and a3 = T must give bit-identical output");
    let e_all = max_abs(&to_f32(&all0), &cpu(t));
    for nk in [t - 1, 64, 33] {
        let got = to_f32(&out_bits(nk as u32));
        let want = cpu(nk);
        let err = max_abs(&got, &want);
        let vs_unmasked = max_abs(&got, &cpu(t));
        println!("enc_attn keys {nk}/{t}: max abs err {err:.3e} (all keys: {e_all:.3e}); differs from all-keys cpu by {vs_unmasked:.3e}");
        assert!(err <= 4e-3, "keys {nk}: err {err}");
        assert!(vs_unmasked > 0.5, "keys {nk}: masking had no visible effect ({vs_unmasked})");
    }
    assert!(e_all <= 4e-3, "all keys: err {e_all}");

    // Short (< 16), exact-tile (16), and multi-group (126, 684) sequence lengths with key masking.
    for (ts, nk) in [(7usize, 5usize), (16, 15), (126, 126), (684, 683)] {
        let qv = rng.vec(H * ts * DH, -0.5, 1.0);
        let kv = rng.vec(H * ts * DH, -1.0, 1.0);
        let vv = rng.vec(H * ts * DH, -1.0, 1.0);
        let (bq, q) = buf_f16(&gpu, &qv);
        let (bk, k) = buf_f16(&gpu, &kv);
        let (bv, v) = buf_f16(&gpu, &vv);
        let bo = buf_zero(&gpu, ts * H * DH * 2);
        let p = pipe_diar_attn(&gpu, &bq, &bk, &bv, &bo, &dummy).unwrap();
        let a3 = if nk == ts { 0 } else { nk as u32 };
        run(&gpu, &p, &whisp_push(ts as u32, H as u32, 0, a3, 0, 0, scale, 0.0), ((ts as u32).div_ceil(diar_attn_rows(&gpu)), H as u32, 1));
        let got = read_f16(&gpu, &bo, ts * H * DH);
        let mut want = vec![0f64; ts * H * DH];
        for h in 0..H {
            for i in 0..ts {
                let qi = &q[(h * ts + i) * DH..][..DH];
                let s: Vec<f64> = (0..nk)
                    .map(|j| qi.iter().zip(&k[(h * ts + j) * DH..][..DH]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale as f64)
                    .collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..DH {
                    want[i * H * DH + h * DH + d] = (0..nk).map(|j| e[j] * v[(h * ts + j) * DH + d] as f64).sum::<f64>() / z;
                }
            }
        }
        let err = max_abs(&got, &want);
        assert!(err <= 4e-3, "ts {ts} nk {nk}: err {err}");
    }
}

/// LayerNorm with the residual add from split-K f32 partials, against an f64 reference for S = 2
/// and 3 (h updated in place, f16 output within f16 rounding), and bit-identical to Whisper's
/// LayerNorm when S = 0.
#[test]
fn ln_splitk_matches_cpu_and_whisper() {
    use kernels::whisper::{pipe_whisp_op, whisp_push, WHISP_OP_ENC_LAYERNORM_F16};
    const D: usize = 512;
    let Some(gpu) = try_gpu() else { return };
    let eps = 1e-5f32;
    let mut rng = Rng(9);
    let h0 = rng.vec(L * D, -20.0, 20.0);
    let ln_w = rng.vec(D, 0.5, 1.5);
    let ln_b = rng.vec(D, -0.5, 0.5);
    let bias = rng.vec(D, -1.0, 1.0);
    let part = rng.vec(3 * L * D, -8.0, 8.0);
    let (b_w, b_b, b_bias, b_part) = (buf_f32(&gpu, &ln_w), buf_f32(&gpu, &ln_b), buf_f32(&gpu, &bias), buf_f32(&gpu, &part));
    let b_h = buf_f32(&gpu, &h0);
    let b_out = buf_zero(&gpu, L * D * 2);
    let dummy = buf_zero(&gpu, 4);
    let pipe = pipe_diar_op(&gpu, DIAR_OP_LN_SPLITK, DIAR_WG_LN_SPLITK, &b_h, &b_w, &b_b, &b_out, &b_part, &b_bias, &dummy).unwrap();
    for s in [2usize, 3] {
        gpu.write_buf(&b_h, bytemuck::cast_slice(&h0)).unwrap();
        run(&gpu, &pipe, &diar_push(D as u32, s as u32, L as u32, 0, 0, 0, eps, 0.0), (L as u32, 1, 1));
        let (h, out) = (read_f32(&gpu, &b_h, L * D), read_f16(&gpu, &b_out, L * D));
        let mut want_h = vec![0f64; L * D];
        let mut want = vec![0f64; L * D];
        for t in 0..L {
            let row: Vec<f64> = (0..D)
                .map(|i| h0[t * D + i] as f64 + (0..s).map(|k| part[(k * L + t) * D + i] as f64).sum::<f64>() + bias[i] as f64)
                .collect();
            let mean = row.iter().sum::<f64>() / D as f64;
            let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / D as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for i in 0..D {
                want_h[t * D + i] = row[i];
                want[t * D + i] = (row[i] - mean) * inv * ln_w[i] as f64 + ln_b[i] as f64;
            }
        }
        let (eh, eo) = (max_abs(&h, &want_h), f16_excess(&out, &want));
        println!("ln_splitk S={s}: residual max abs err {eh:.3e}, output excess over f16 rounding {eo:.3e}");
        assert!(eh <= 1e-4, "S {s}: residual err {eh}");
        assert!(eo <= 1e-4, "S {s}: output err {eo}");
    }
    // S = 0: no add, the same bits as Whisper's LayerNorm.
    let whisper = pipe_whisp_op(&gpu, WHISP_OP_ENC_LAYERNORM_F16, 256, &b_h, &b_w, &b_b, &b_out, &dummy, &dummy, &dummy).unwrap();
    let bits = |pipe: &vk::Pipe, push: Vec<u8>| -> Vec<u16> {
        gpu.write_buf(&b_h, bytemuck::cast_slice(&h0)).unwrap();
        gpu.write_buf(&b_out, &vec![0xFFu8; L * D * 2]).unwrap();
        run(&gpu, pipe, &push, (L as u32, 1, 1));
        let mut v = vec![0u16; L * D];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut v)).unwrap();
        v
    };
    let want = bits(&whisper, whisp_push(D as u32, 0, 0, 0, 0, 0, eps, 0.0));
    assert_eq!(bits(&pipe, diar_push(D as u32, 0, L as u32, 0, 0, 0, eps, 0.0)), want, "S = 0 differs from Whisper's LayerNorm");
}
