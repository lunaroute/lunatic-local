#![cfg(target_os = "macos")]
//! Adversarial parity of `qwen4_verify_nax.metal` in the shapes of Qwen4-35B-A3B: extreme codes, scales and activations,
//! every token count from 2 to 8 and some up to 16, the last expert, outputs with guard words behind them, and repeated
//! runs, which must agree bit for bit. References are summed in f64 from the definition of each step, and a token's
//! results may not depend on how many others it runs with. Skips without Neural Accelerators.

use half::{bf16, f16};
use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE, OP_SOFTCAP_ARGMAX};
use kernels::qwen4::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe};

fn gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
}

struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// In [0, 1), with all of f32's mantissa bits in use.
    fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, a: f32) -> f32 {
        (self.unit() * 2.0 - 1.0) * a
    }
}

fn buf<T: bytemuck::Pod>(g: &Gpu, v: &[T]) -> Buf {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(4).max(64), 0);
    let b = g.alloc(padded.len() as u64).unwrap();
    g.write_buf(&b, &padded).unwrap();
    b
}

const GUARD: usize = 256;

/// `n` words of 0xAB with `GUARD` more behind them.
fn guarded(g: &Gpu, words: usize) -> Buf {
    buf(g, &vec![0xABAB_ABABu32; words + GUARD])
}

fn words(g: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n + GUARD];
    g.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    assert!(v[n..].iter().all(|&w| w == 0xABAB_ABAB), "wrote past the end of its output");
    v.truncate(n);
    v
}

fn go(g: &Gpu, p: &Pipe, push: &[u8], gx: u32, gy: u32) {
    g.run_items(&[Item::Dispatch2(p, push, gx, gy, false)], 1).unwrap();
}

/// Runs a dispatch several times and returns its outputs, which must not change from run to run.
fn stable(g: &Gpu, name: &str, p: &Pipe, push: &[u8], gx: u32, gy: u32, outs: &[(&Buf, usize)]) -> Vec<Vec<u32>> {
    go(g, p, push, gx, gy);
    let first: Vec<Vec<u32>> = outs.iter().map(|(b, n)| words(g, b, *n)).collect();
    for i in 0..12 {
        go(g, p, push, gx, gy);
        for ((b, n), f) in outs.iter().zip(&first) {
            assert!(words(g, b, *n) == *f, "{name}: run {i} differs from the first");
        }
    }
    first
}

fn f32s(w: &[u32]) -> &[f32] {
    bytemuck::cast_slice(w)
}
fn i8s(w: &[u32]) -> &[i8] {
    bytemuck::cast_slice(w)
}

/// Q8_0 blocks `(codes, scales)` against the values they should hold, each within `slack` before rounding.
fn check_q8(name: &str, q: &[i8], sa: &[f32], want: &[f64], slack: impl Fn(usize) -> f64) {
    for (b, w) in want.chunks(32).enumerate() {
        let top = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s = slack(b * 32);
        let d = sa[b] as f64;
        assert!((d * 127.0 - top).abs() <= s + 1e-6 * top, "{name} block {b}: scale {d}, want {}", top / 127.0);
        for (i, v) in w.iter().enumerate() {
            let got = q[b * 32 + i] as f64 * d;
            assert!((got - v).abs() <= 0.5001 * d + 2.0 * s, "{name} block {b} value {i}: got {got}, want {v} (step {d})");
        }
    }
}

/// Token counts of the kernels that take 16.
const COUNTS: [usize; 11] = [2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16];

/// Asserts that the values of token `t`, `n` a token, are those of a pass of 8: `eight[0]` ran tokens 0 to 7, `eight[1]` 8 to 15.
fn same_as_eight<T: PartialEq + std::fmt::Debug>(name: &str, got: &[T], eight: &[Vec<T>], n: usize) {
    for (i, v) in got.iter().enumerate() {
        let (t, w) = (i / n, &eight[i / n / 8][i / n % 8 * n + i % n]);
        assert!(v == w, "{name}: token {t} value {} is {v:?}, in a pass of 8 {w:?}", i % n);
    }
}

#[test]
fn dense_extremes() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(1);
    // (rows, inputs, columns, splits): the choices of `nax_verify_tile` for the model's tensors, and rows no tile divides.
    let shapes = [
        (260usize, 8192usize, 16u32, 32u32),
        (64, 2048, 16, 16),
        (33, 2048, 16, 16),
        (128, 128, 16, 16),
        (2048, 512, 32, 4),
        (1027, 2048, 32, 8),
        (2048, 4096, 32, 8),
        (545, 256, 32, 4),
    ];
    for canon in [Canonical::Q8, Canonical::Bf16, Canonical::F16] {
        for (n, k, cols, splits) in shapes {
            let q8 = canon == Canonical::Q8;
            let (mut codes, mut scales, mut asc): (Vec<u8>, Vec<u16>, Vec<f32>) = Default::default();
            let acts: Vec<u8>;
            let (mut w, mut x) = (vec![0.0f64; n * k], vec![0.0f64; 16 * k]);
            if q8 {
                let c: Vec<i8> = (0..n * k)
                    .map(|i| match i / k % 4 {
                        0 => if r.bits() & 1 == 0 { -128 } else { 127 },
                        1 => -128,
                        _ => r.bits() as i8,
                    })
                    .collect();
                let s: Vec<f16> = (0..n * k / 32).map(|_| f16::from_f32((r.sym(8.0)).exp2() * 1e-3)).collect();
                w.iter_mut().enumerate().for_each(|(i, w)| *w = c[i] as f64 * s[i / 32].to_f64());
                let a: Vec<i8> = (0..16 * k).map(|i| match i / k % 3 { 0 => -127, 1 => if r.bits() & 1 == 0 { -127 } else { 127 }, _ => (r.bits() % 255) as i32 as i8 }).collect();
                asc = (0..16 * k / 32).map(|_| r.sym(10.0).exp2()).collect();
                x.iter_mut().enumerate().for_each(|(i, x)| *x = a[i] as f64 * asc[i / 32] as f64);
                codes = bytemuck::cast_slice(&c).to_vec();
                scales = s.iter().map(|s| s.to_bits()).collect();
                acts = bytemuck::cast_slice(&a).to_vec();
            } else {
                for w in w.iter_mut() {
                    let v = r.sym(1.0) * r.sym(6.0).exp2() * 0.01;
                    let bits = if canon == Canonical::F16 { f16::from_f32(v).to_bits() } else { bf16::from_f32(v).to_bits() };
                    *w = if canon == Canonical::F16 { f16::from_bits(bits).to_f64() } else { bf16::from_bits(bits).to_f64() };
                    codes.extend(bits.to_le_bytes());
                }
                // Tokens of very different size, as raw residuals are: 1e-4 to 1e3.
                let a: Vec<f32> = (0..16 * k).map(|i| r.sym(1.0) * [1.0f32, 1e-4, 1e3, 30.0, 1e-2, 1.0, 300.0, 1e-3][i / k % 8]).collect();
                x.iter_mut().zip(&a).for_each(|(x, a)| *x = *a as f64);
                acts = bytemuck::cast_slice(&a).to_vec();
                asc.push(0.0);
                scales.push(0);
            }
            let (b_c, b_s, b_x, b_a) = (buf(&g, &codes), buf(&g, &scales), buf(&g, &acts), buf(&g, &asc));
            let eight = [0usize, 8].map(|t| {
                let size = acts.len() / 16;
                let (x, a) = (buf(&g, &acts[t * size..][..8 * size]), if q8 { buf(&g, &asc[t * k / 32..][..k / 4]) } else { buf(&g, &asc) });
                let out = guarded(&g, 8 * n);
                let p = pipe_dense_verify_nax(&g, canon, 8, cols, splits, &b_c, &b_s, &x, &a, &out).unwrap();
                go(&g, &p, bytemuck::cast_slice(&[n as u32, k as u32 / 32, 0]), (n as u32).div_ceil(cols), 1);
                words(&g, &out, 8 * n)
            });
            for m in COUNTS {
                let out = guarded(&g, m * n);
                let p = pipe_dense_verify_nax(&g, canon, m as u32, cols, splits, &b_c, &b_s, &b_x, &b_a, &out).unwrap();
                let push = [n as u32, k as u32 / 32, 0];
                let name = format!("{canon:?} {n}x{k} m={m}");
                let got = stable(&g, &name, &p, bytemuck::cast_slice(&push), (n as u32).div_ceil(cols), 1, &[(&out, m * n)]).remove(0);
                same_as_eight(&name, &got, &eight, n);
                let mut worst = 0.0f64;
                for (i, v) in f32s(&got).iter().enumerate() {
                    let (wr, xr) = (&w[i % n * k..][..k], &x[i / n * k..][..k]);
                    let want: f64 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let size: f64 = wr.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let e = (*v as f64 - want).abs() / size;
                    worst = worst.max(e);
                    assert!(e < 1e-6, "{name} token {} row {}: got {v}, want {want}, summands {size}", i / n, i % n);
                }
                if m == 16 {
                    eprintln!("dense {name}: worst error {worst:.1e} of the summands");
                }
                if q8 && cols == 32 {
                    let tiles = n.div_ceil(32);
                    let out = guarded(&g, 2 * m * tiles);
                    let p = pipe_dense_verify_nax(&g, canon, m as u32, cols, splits, &b_c, &b_s, &b_x, &b_a, &out).unwrap();
                    let push = [n as u32, k as u32 / 32, 2];
                    let best = stable(&g, &name, &p, bytemuck::cast_slice(&push), tiles as u32, 1, &[(&out, 2 * m * tiles)]).remove(0);
                    for t in 0..m {
                        let row = &f32s(&got)[t * n..][..n];
                        for tile in 0..tiles {
                            let r0 = (tile * 32).min(n - 32);
                            let top = row[r0..r0 + 32].iter().cloned().fold(f32::MIN, f32::max);
                            let at = r0 + row[r0..r0 + 32].iter().position(|v| *v == top).unwrap();
                            assert_eq!(f32::from_bits(best[t * tiles + tile]), top, "{name} best of tile {tile}");
                            assert_eq!(best[(m + t) * tiles + tile] as usize, at, "{name} best row of tile {tile}");
                        }
                    }
                    let top = guarded(&g, m);
                    let p = pipe_ink_op_spec(&g, OP_ARGMAX_REDUCE, &out, &b_a, &b_a, &out, &top, &b_a).unwrap();
                    go(&g, &p, &ink_op_push(OP_ARGMAX_REDUCE, tiles as u32, (m * tiles) as u32, 0, 0, 0, 0.0, 0.0), 1, m as u32);
                    for (t, at) in words(&g, &top, m).into_iter().enumerate() {
                        let row = &f32s(&got)[t * n..][..n];
                        let want = (0..n).fold(0, |b, i| if row[i] > row[b] { i } else { b });
                        assert_eq!(at as usize, want, "{name} best row of token {t}");
                    }
                }
            }
        }
    }
}

const N_EXP: usize = 256;

/// `rows x k` experts of which only `used` hold weights, the others garbage a wrong index would read.
fn experts(g: &Gpu, c: Canonical, rows: usize, k: usize, used: &[usize], r: &mut Rng) -> (Buf, Buf, Vec<Vec<f32>>) {
    let (be, bb) = (c.block_elems() as usize, c.block_bytes() as usize);
    let seg = |s: u8| quant::segments(c).iter().filter(|x| x.0 == s).map(|x| x.2 as usize).sum::<usize>();
    let blocks = rows * k / be;
    let (cs, ps) = (seg(quant::STREAM_CODES), seg(quant::STREAM_PARAMS));
    let mut codes = vec![0x5Au8; N_EXP * blocks * cs];
    let mut params = vec![0x5Au8; N_EXP * blocks * ps];
    let mut w = Vec::new();
    for &e in used {
        let mut dense = vec![0.0f32; rows * k];
        for b in 0..blocks {
            let style = (b * be / k) % 5;
            let mut raw: Vec<u8> = (0..bb).map(|_| match style { 0 => 0xFF, 1 => 0x00, _ => r.bits() as u8 }).collect();
            let s = r.sym(4.0).exp2();
            let mut put = |at: usize, v: f32| raw[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
            match c {
                Canonical::Q4K | Canonical::Q5K => {
                    put(0, 1e-4 * s);
                    put(2, 7e-5 * s);
                }
                Canonical::Q6K => put(208, 1e-5 * s),
                Canonical::Iq4Xs => put(0, 1e-5 * s),
                Canonical::Q8 => put(0, 3e-4 * s),
                _ => unreachable!(),
            }
            quant::dequant_row(c, &raw, &mut dense[b * be..][..be]);
            let (mut cat, mut pat) = ((e * blocks + b) * cs, (e * blocks + b) * ps);
            for &(stream, off, len) in quant::segments(c) {
                let (dst, at) = if stream == quant::STREAM_CODES { (&mut codes, &mut cat) } else { (&mut params, &mut pat) };
                dst[*at..*at + len as usize].copy_from_slice(&raw[off as usize..(off + len) as usize]);
                *at += len as usize;
            }
        }
        w.push(dense);
    }
    (buf(g, &codes), buf(g, &params), w)
}

fn dot(w: &[f32], x: &[f64]) -> (f64, f64) {
    w.iter().zip(x).fold((0.0, 0.0), |(s, a), (w, x)| (s + *w as f64 * x, a + (*w as f64 * x).abs()))
}

/// Codes, their scales and their values: `n` rows of `k`.
struct Acts {
    k: usize,
    q: Vec<i8>,
    s: Vec<f32>,
    x: Vec<f64>,
}

impl Acts {
    fn new(n: usize, k: usize, r: &mut Rng) -> Self {
        let q: Vec<i8> = (0..n * k).map(|i| match i / k % 3 { 0 => -127, 1 => if r.bits() & 1 == 0 { 127 } else { -127 }, _ => (r.bits() % 255) as i32 as i8 }).map(|v: i8| v.max(-127)).collect();
        let s: Vec<f32> = (0..n * k / 32).map(|_| r.sym(4.0).exp2() * 1e-2).collect();
        let x: Vec<f64> = q.iter().enumerate().map(|(i, q)| *q as f64 * s[i / 32] as f64).collect();
        Acts { k, q, s, x }
    }
    fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.k..][..self.k]
    }
    fn upload(&self, g: &Gpu, rows: impl Iterator<Item = usize> + Clone) -> (Buf, Buf) {
        let q: Vec<i8> = rows.clone().flat_map(|i| self.q[i * self.k..][..self.k].iter().copied()).collect();
        let s: Vec<f32> = rows.flat_map(|i| self.s[i * self.k / 32..][..self.k / 32].iter().copied()).collect();
        (buf(g, &q), buf(g, &s))
    }
}

#[test]
fn experts_extremes() {
    use Canonical::*;
    // In the model's shape: one expert every token takes (the last), one only the second token takes, and seven that
    // alternate tokens share.
    let used: Vec<usize> = vec![0, 3, 17, 64, 100, 128, 200, 201, 255];
    let shared: Vec<Vec<usize>> = (0..16)
        .map(|t| {
            let mut v = vec![8, (t % 2) * 2 + 1, 2, 4, 5, 6, 7, if t == 1 { 0 } else { 3 - (t % 2) * 2 }];
            v.rotate_left(t % 8);
            v
        })
        .collect();
    // 128 experts of one token each, and tokens that draw from 24, some experts far more often than others.
    let apart: Vec<Vec<usize>> = (0..16).map(|t| (0..8).map(|i| i * 16 + (t * 7 + i) % 16).collect()).collect();
    let mut r = Rng(8);
    let drawn: Vec<Vec<usize>> = (0..16)
        .map(|_| {
            let mut v: Vec<usize> = Vec::new();
            while v.len() < 8 {
                let e = (r.unit() * r.unit() * 24.0) as usize;
                if !v.contains(&e) { v.push(e) }
            }
            v
        })
        .collect();
    for c in [Iq4Xs, Q4K, Q5K, Q6K, Q8] {
        check_experts(c, 512, 2048, &used, &shared, &COUNTS);
        check_experts(c, 256, 512, &(0..128).map(|i| i * 2 + 1).collect::<Vec<_>>(), &apart, &[9, 12, 13, 16]);
        check_experts(c, 256, 512, &(0..24).map(|i| i * 10 + 3).collect::<Vec<_>>(), &drawn, &[9, 12, 13, 16]);
    }
}

/// Token `t` takes the experts `used[route[t][..]]`.
fn check_experts(c: Canonical, n_ff: usize, e: usize, used: &[usize], route: &[Vec<usize>], counts: &[usize]) {
    let Some(g) = gpu() else { return };
    let mut r = Rng(2);
    let ((gc, gp, gw), (uc, up, uw), (dc, dp, dw)) =
        (experts(&g, c, n_ff, e, used, &mut r), experts(&g, c, n_ff, e, used, &mut r), experts(&g, c, e, n_ff, used, &mut r));
    let fmt = canonical_moe_fmt(c);
    assert!(moe_verify_nax_supported(&g, fmt, n_ff as u32, e as u32) && moe_verify_nax_supported(&g, fmt, e as u32, n_ff as u32));
    for v in route {
        assert!((0..8).all(|i| !v[..i].contains(&v[i])) && v.len() == 8, "the test's own routing repeats an expert");
    }
    // Activations by token, and by slot for the down projection, whose rows the kernel takes in sorted order.
    let (x, xs) = (Acts::new(16, e, &mut r), Acts::new(128, n_ff, &mut r));
    let rw: Vec<f32> = (0..128).map(|_| r.unit()).collect();
    // Codes and scales of gate + up, and the down projection's sums, by slot, of tokens t0 .. t0 + m.
    let run = |t0: usize, m: usize| -> (Vec<i8>, Vec<u32>, Vec<u32>) {
        let mut slots: Vec<(usize, u32)> = (0..m).flat_map(|t| route[t0 + t].iter().enumerate().map(move |(i, e)| (*e, (t * 8 + i) as u32))).collect();
        slots.sort();
        let mut tab = vec![0u32];
        for (i, s) in slots.iter().enumerate() {
            if i == 0 || slots[i - 1].0 != s.0 {
                tab.extend([used[s.0] as u32, i as u32, 0]);
                tab[0] += 1;
            }
            *tab.last_mut().unwrap() += 1;
        }
        let (b_slots, b_tab) = (buf(&g, &slots.iter().map(|s| s.1).collect::<Vec<_>>()), buf(&g, &tab));
        let n = m * 8;
        let name = format!("{c:?} {n_ff}x{e} m={m}");

        let (b_x, b_sa) = x.upload(&g, t0..t0 + m);
        let (oq, os) = (guarded(&g, n * n_ff / 4), guarded(&g, n * n_ff / 32));
        let p = pipe_q4_moe_verify_nax(&g, true, fmt, m as u32, 2, &gc, &gp, &b_x, &b_sa, &b_slots, &b_tab, &uc, &up, &oq, &os).unwrap();
        let pc = PcQ4MoeMm { m: n_ff as u32, k: e as u32, k_exp: 8 };
        // The indirect grid is exact; a direct one may ask for more tiles than there are.
        let sorted = stable(&g, &name, &p, bytemuck::bytes_of(&pc), n_ff as u32 / VERIFY_NAX_GATE_UP_ROWS, n as u32, &[(&oq, n * n_ff / 4), (&os, n * n_ff / 32)]);
        let (mut q, mut sa) = (vec![0i8; n * n_ff], vec![0u32; n * n_ff / 32]);
        for (i, s) in slots.iter().enumerate() {
            q[s.1 as usize * n_ff..][..n_ff].copy_from_slice(&i8s(&sorted[0])[i * n_ff..][..n_ff]);
            sa[s.1 as usize * n_ff / 32..][..n_ff / 32].copy_from_slice(&sorted[1][i * n_ff / 32..][..n_ff / 32]);
        }

        let (b_x, b_sa) = xs.upload(&g, slots.iter().map(|s| t0 * 8 + s.1 as usize));
        let (b_rw, o) = (buf(&g, &rw[t0 * 8..][..n]), guarded(&g, n * e));
        let p = pipe_q4_moe_verify_nax(&g, false, fmt, m as u32, 1, &dc, &dp, &b_x, &b_sa, &b_slots, &b_tab, &b_rw, &b_rw, &o, &b_rw).unwrap();
        let pc = PcQ4MoeMm { m: e as u32, k: n_ff as u32, k_exp: 8 };
        let down = stable(&g, &name, &p, bytemuck::bytes_of(&pc), e as u32 / VERIFY_NAX_DOWN_ROWS, n as u32, &[(&o, n * e)]).remove(0);
        (q, sa, down)
    };

    let last = *counts.last().unwrap();
    let (mut want, mut slack) = (vec![0.0f64; last * 8 * n_ff], vec![0.0f64; last * 8 * n_ff]);
    let mut want_down = vec![(0.0f64, 0.0f64); last * 8 * e];
    for s in 0..last * 8 {
        let at = route[s / 8][s % 8];
        for row in 0..n_ff {
            let ((gv, ga), (uv, ua)) = (dot(&gw[at][row * e..][..e], x.row(s / 8)), dot(&uw[at][row * e..][..e], x.row(s / 8)));
            want[s * n_ff + row] = gv / (1.0 + (-gv).exp()) * uv;
            slack[s * n_ff + row] = 1e-6 * (ga * uv.abs() + ua * gv.abs().max(0.3) + ga * ua * 1e-6);
        }
        for row in 0..e {
            let (v, a) = dot(&dw[at][row * n_ff..][..n_ff], xs.row(s));
            want_down[s * e + row] = (v * rw[s] as f64, a);
        }
    }
    let eight = [run(0, 8), run(8, 8)];
    for &m in counts {
        let (q, sa, down) = run(0, m);
        let name = format!("{c:?} {n_ff}x{e} m={m}");
        same_as_eight(&format!("{name} gate+up"), &q, &[eight[0].0.clone(), eight[1].0.clone()], 8 * n_ff);
        same_as_eight(&format!("{name} gate+up scales"), &sa, &[eight[0].1.clone(), eight[1].1.clone()], n_ff / 4);
        same_as_eight(&format!("{name} down"), &down, &[eight[0].2.clone(), eight[1].2.clone()], 8 * e);
        check_q8(&format!("{name} gate+up"), &q, f32s(&sa), &want[..m * 8 * n_ff], |at| slack[at..at + 32].iter().cloned().fold(0.0, f64::max));
        for (i, (got, (v, a))) in f32s(&down).iter().zip(&want_down).enumerate() {
            assert!((*got as f64 - v).abs() <= 1e-6 * a, "{name} down slot {} row {}: got {got}, want {v}", i / e, i % e);
        }
    }
}

#[test]
fn mix_extremes() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(9);
    let (n, k) = (2048usize, 256usize);
    let codes: Vec<i8> = (0..4 * n * k).map(|i| match i / k % 4 { 0 => if r.bits() & 1 == 0 { -128 } else { 127 }, 1 => -128, _ => r.bits() as i8 }).collect();
    let scales: Vec<f16> = (0..4 * n * k / 32).map(|_| f16::from_f32(r.sym(4.0).exp2() * 1e-4)).collect();
    let q: Vec<i8> = (0..16 * k).map(|i| if i / k % 3 == 0 { -127 } else { (r.bits() % 255) as i32 as i8 }).collect();
    let sa: Vec<f32> = (0..16 * k / 32).map(|_| r.sym(5.0).exp2() * 1e-3).collect();
    let xn: Vec<f32> = (0..16 * 4 * n).map(|i| r.sym(1.0) * [1.0f32, 1e-4, 1e3, 30.0, 1e-2, 1.0, 300.0, 1e-3][i / (4 * n) % 8]).collect();
    let (b_c, b_s) = (buf(&g, &codes), buf(&g, &scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>()));
    let run = |t: usize, m: usize| {
        let (x, a, xn) = (buf(&g, &q[t * k..][..m * k]), buf(&g, &sa[t * k / 32..][..m * k / 32]), buf(&g, &xn[t * 4 * n..][..m * 4 * n]));
        let (cur, oq, os) = (guarded(&g, m * n), guarded(&g, m * n / 4), guarded(&g, m * n / 32));
        let p = pipe_q4_hc_mix_verify_nax(&g, m as u32, &b_c, &b_s, &x, &a, &xn, &cur, &oq, &os).unwrap();
        let push = q4_op_push(Q4_OP_HC_UP_MIX_VERIFY, n as u32, k as u32, 0, 0, 0, 0.25, 0.0);
        stable(&g, &format!("mix m={m}"), &p, &push, n as u32 / 32, 1, &[(&cur, m * n), (&oq, m * n / 4), (&os, m * n / 32)])
    };
    let mut want = vec![0.0f64; 16 * n];
    let mut slack = vec![0.0f64; 16 * n];
    for (i, w) in want.iter_mut().enumerate() {
        let (t, c) = (i / n, i % n);
        for s in 0..4 {
            let row = s * n + c;
            let (v, a) = (0..k).fold((0.0f64, 0.0f64), |(v, a), j| {
                let p = codes[row * k + j] as f64 * scales[(row * k + j) / 32].to_f64() * q[t * k + j] as f64 * sa[(t * k + j) / 32] as f64;
                (v + p, a + p.abs())
            });
            let x = xn[(t * 4 + s) * n + c] as f64 * 0.25;
            *w += x / (1.0 + (-v).exp());
            slack[i] += 1e-6 * x.abs() * (1.0 + a);
        }
    }
    let eight = [run(0, 8), run(8, 8)];
    for m in COUNTS {
        let out = run(0, m);
        let name = format!("mix m={m}");
        for (i, per) in [n, n / 4, n / 32].into_iter().enumerate() {
            same_as_eight(&name, &out[i], &[eight[0][i].clone(), eight[1][i].clone()], per);
        }
        for (i, v) in f32s(&out[0]).iter().enumerate() {
            assert!((*v as f64 - want[i]).abs() <= slack[i], "{name} token {} column {}: got {v}, want {}", i / n, i % n, want[i]);
        }
        check_q8(&name, i8s(&out[1]), f32s(&out[2]), &want[..m * n], |at| slack[at..at + 32].iter().cloned().fold(0.0, f64::max));
    }
}

/// The steps that need no kernel of their own for 16 tokens: one threadgroup row a token, whatever `m` they are built for.
#[test]
fn other_steps_take_16_tokens() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(10);
    let (e, eps) = (2048usize, 1e-6f32);
    // Words a token of each buffer, all of which are inputs and outputs, and the words all tokens share.
    let mut check = |name: &str, tok: [usize; 6], all: [usize; 6], gx: usize, push: Vec<u8>, pipe: &dyn Fn(u32, &[Buf]) -> Pipe| {
        let data: Vec<Vec<f32>> = (0..6)
            .map(|i| (0..tok[i] * 16 + all[i]).map(|j| r.sym(1.0) * if tok[i] > 0 { [1.0f32, 1e-3, 100.0, 5.0, 1e-2, 1.0, 30.0, 0.1][j / tok[i] % 8] } else { 1.0 }).collect())
            .collect();
        let run = |t: usize, m: usize| -> Vec<Vec<u32>> {
            let bufs: Vec<Buf> = (0..6).map(|i| if tok[i] > 0 { buf(&g, &data[i][t * tok[i]..][..m * tok[i]]) } else { buf(&g, &data[i]) }).collect();
            go(&g, &pipe(m as u32, &bufs), &push, gx as u32, m as u32);
            (0..6).map(|i| {
                let mut v = vec![0u32; m * tok[i]];
                g.read_buf(&bufs[i], bytemuck::cast_slice_mut(&mut v)).unwrap();
                v
            }).collect()
        };
        let (eight, wide) = ([run(0, 8), run(8, 8)], run(0, 16));
        assert!((0..6).any(|i| wide[i] != bytemuck::cast_slice::<f32, u32>(&data[i][..16 * tok[i]])), "{name} wrote nothing");
        for i in (0..6).filter(|&i| tok[i] > 0) {
            same_as_eight(&format!("{name} buffer {i}"), &wide[i], &[eight[0][i].clone(), eight[1][i].clone()], tok[i]);
        }
    };
    let op = |op: u32| move |g: &Gpu, m: u32, b: &[Buf]| pipe_q4_op(g, op, m, &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]).unwrap();
    let u = |v: usize| v as u32;
    let mut q4 = |name: &str, code: u32, tok: [usize; 6], all: [usize; 6], gx: usize, a: [usize; 5], f0: f32| {
        check(name, tok, all, gx, q4_op_push(code, u(a[0]), u(a[1]), u(a[2]), u(a[3]), u(a[4]), f0, 0.0), &|m, b| op(code)(&g, m, b));
    };
    q4("stream norm", Q4_OP_HC_NORM_Q, [4 * e, 0, 4 * e, e, e / 8, 0], [0, 4 * e, 0, 0, 0, 1], 4, [e, 4, 0, 0, 0], eps);
    q4("low-rank SiLU", Q4_OP_HC_LO_SILU_Q, [260, 4, 256, 64, 8, 0], [0, 0, 0, 0, 0, 1], 1, [256, 260, 4, 1, 0], 0.25);
    q4("gate mix", Q4_OP_HC_GATE_MIX_Q, [4 * e, 4 * e, e, e / 4, e / 32, 0], [0, 0, 0, 0, 0, 1], e / 256, [e, 4, 0, 0, 0], 0.25);
    q4("shared SwiGLU", Q4_OP_SWIGLU_Q, [1024, 0, 0, 128, 16, 0], [0, 1, 1, 0, 0, 1], 2, [512, 16, 1, 0, 0], 0.0);
    q4("PLE gate and norm", Q4_OP_PLE_GATE_NORM, [4 * e, 4 * e, e, 0, 4 * e, 4 * e], [0, 0, 0, 12 * e, 0, 0], 4, [e, 4, 0, 0, 0], eps);
    q4("drafter tap", Q4_OP_PACK_TAP_F16, [e, 5 * e / 2, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1], e / 512, [e, 5 * e, 3 * e, 0, 0], 0.0);
    q4("experts' sum", Q4_OP_MOE_SHEXP_COMBINE, [8 * e, e, e, 0, 4, 4 * e], [0, 0, 0, e, 0, 0], 1, [e, 8, 4, 0, 0], 0.0);
    q4("recurrent key norm", Q4_OP_GDN_QK_NORM_GB, [64 * 128, 64, 0, 0, 64, 0], [0, 0, 32, 32, 0, 16], 33, [16, 128, 32, 64 * 128, 0], eps);
    q4("recurrent output norm", Q4_OP_GDN_NORM_GATE_Q, [32 * 128, 96 * 128, 0, 32 * 32, 32 * 4, 0], [0, 0, 128, 0, 0, 1], 32, [128, 32, 64 * 128, 96 * 128, 0], eps);
    // The joining of attention's parts reads scores and sums that are never negative; its odd words here are tame enough.
    let pc = PcQ4QsaDecXmx { layer: 0, ctx: 1024, n_head: 16, n_kv: 2, top_blk: 512, split_k: 8, scale: 1.0 / 16.0 };
    check("attention's parts", [16 * 256, 8 * 16 * 256, 8 * 16 * 2, 16 * 64, 16 * 8, 0], [0, 0, 0, 0, 0, 16], 16, bytemuck::bytes_of(&pc).to_vec(), &|m, b| {
        // A random mode word can enable multislot and skip tokens 8..16.
        g.write_buf(&b[5], bytemuck::cast_slice(&frame(0, m as usize, false))).unwrap();
        pipe_q4_qsa_dec_xmx(&g, 1, true, &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]).unwrap()
    });
    let v = 5000usize;
    check("best of 64 parts", [v, 64, 0, 64, 0, 0], [0, 0, 1, 0, 1, 1], 64, ink_op_push(OP_SOFTCAP_ARGMAX, v as u32, 0, v as u32, 0, 0, 0.0, 0.0), &|_, b| {
        pipe_ink_op_spec(&g, OP_SOFTCAP_ARGMAX, &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]).unwrap()
    });
    check("best of all", [64, 0, 0, 64, 1, 0], [0, 1, 1, 0, 0, 1], 1, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), &|_, b| {
        pipe_ink_op_spec(&g, OP_ARGMAX_REDUCE, &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]).unwrap()
    });
}

const TREE: [usize; 8] = [0, 0, 0, 1, 1, 2, 3, 6];
fn ancestors(m: usize) -> u8 {
    if m == 0 { 1 } else { ancestors(TREE[m]) | 1 << m }
}
fn frame(pos0: usize, tokens: usize, tree: bool) -> Vec<u32> {
    let mut f = vec![0u32; 16];
    (f[0], f[1], f[2]) = (pos0 as u32, 1, 2);
    f[6] = 0x2000_0000 | tokens as u32;
    if tree {
        f[6] |= Q4_RMODE_TREE;
        for t in 0..8 {
            f[8] |= (TREE[t] as u32) << (4 * t);
            f[10 + t / 4] |= (ancestors(t) as u32) << (8 * (t % 4));
        }
    }
    f
}

#[test]
fn delta_rule_real_shape() {
    let Some(g) = gpu() else { return };
    let (nv, nk, s, layer) = (32usize, 16usize, 128usize, 2usize);
    let conv = (2 * nk + nv) * s;
    let zs = conv + nv * s;
    let slot = 3 * nv * s * s; // three layers
    let mut r = Rng(3);
    for size in [1e-3f32, 1.0, 200.0] {
        let state: Vec<f16> = (0..2 * slot).map(|_| f16::from_f32(r.sym(size))).collect();
        let b_st = buf(&g, &state.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for (m, used, tree) in [(3usize, 3usize, false), (4, 3, false), (4, 4, true), (5, 5, false), (6, 6, false), (7, 7, true), (8, 5, false), (8, 7, true), (8, 8, false), (8, 8, true)] {
            let mut qkv: Vec<f32> = (0..m * conv).map(|_| r.sym(1.0)).collect();
            for t in 0..m {
                qkv[t * conv..][..2 * nk * s].iter_mut().for_each(|v| *v *= 0.15); // unit length
                qkv[t * conv + 2 * nk * s..][..nv * s].iter_mut().for_each(|v| *v *= size);
            }
            // The key of token 1 repeats token 0's, so that its update meets what token 0 just wrote.
            qkv.copy_within(nk * s..2 * nk * s, conv + nk * s);
            let gb: Vec<f32> = (0..2 * m * nv).map(|i| if i / nv % 2 == 0 { -r.unit() * if i % 5 == 0 { 4.0 } else { 0.05 } } else { r.unit() }).collect();
            let qkvz: Vec<f32> = (0..m * zs).map(|_| r.sym(6.0)).collect();
            let norm: Vec<f32> = (0..s).map(|_| 1.0 + r.sym(0.5)).collect();
            let mut want = vec![0.0f64; used * nv * s];
            for h in 0..nv {
                let kh = h % nk;
                for j in 0..s {
                    let mut rows: Vec<Vec<f64>> = Vec::new();
                    for t in 0..used {
                        let mut row: Vec<f64> = if t == 0 {
                            state[slot + ((layer * nv + h) * s + j) * s..][..s].iter().map(|v| v.to_f64()).collect()
                        } else {
                            rows[if tree { TREE[t] } else { t - 1 }].clone()
                        };
                        let x = &qkv[t * conv..][..conv];
                        let d = (gb[2 * t * nv + h] as f64).exp();
                        row.iter_mut().for_each(|v| *v *= d);
                        let k = &x[(nk + kh) * s..][..s];
                        let dl = (x[(2 * nk + h) * s + j] as f64 - row.iter().zip(k).map(|(a, b)| a * *b as f64).sum::<f64>()) * gb[(2 * t + 1) * nv + h] as f64;
                        row.iter_mut().zip(k).for_each(|(v, k)| *v += dl * *k as f64);
                        want[(t * nv + h) * s + j] = row.iter().zip(&x[kh * s..]).map(|(a, b)| a * *b as f64).sum::<f64>() / (s as f64).sqrt();
                        rows.push(row);
                    }
                }
            }
            let mut slack = vec![0.0f64; used * nv];
            for (i, head) in want.chunks_mut(s).enumerate() {
                let rms = (head.iter().map(|v| v * v).sum::<f64>() / s as f64 + 1e-6).sqrt();
                // Sums of 128 products of size `size`/8 lose about this much, before the norm divides by the RMS.
                slack[i] = 1e-5 * (size as f64 + rms) / rms;
                for (j, v) in head.iter_mut().enumerate() {
                    *v *= norm[j] as f64 / rms / (1.0 + (-qkvz[i / nv * zs + conv + i % nv * s + j] as f64).exp());
                }
            }
            let b = [&qkv, &gb, &qkvz, &norm].map(|v| buf(&g, v));
            let b_f = buf(&g, &frame(9, used, tree));
            let (oq, os) = (guarded(&g, m * nv * s / 4), guarded(&g, m * nv * 4));
            let pc = PcQ4GdnVerify { block: layer as u32, n_v_heads: nv as u32, n_k_heads: nk as u32, z_stride: zs as u32, conv_dim: conv as u32, snap_stride: slot as u32 | 0x8000_0000, eps: 1e-6 };
            let p = pipe_q4_gdn_verify_nax(&g, m as u32, &b[0], &b[1], &b_st, &b_f, &b[2], &b[3], &oq, &os).unwrap();
            let name = format!("delta rule size={size} m={m} used={used} tree={tree}");
            let out = stable(&g, &name, &p, bytemuck::bytes_of(&pc), nv as u32, 1, &[(&oq, m * nv * s / 4), (&os, m * nv * 4)]);
            check_q8(&name, i8s(&out[0]), f32s(&out[1]), &want, |at| slack[at / s]);
            assert!(out[1][used * nv * 4..].iter().all(|&w| w == 0xABAB_ABAB), "{name}: wrote a token not in use");
        }
    }
}

#[test]
fn attention_real_shape() {
    let Some(g) = gpu() else { return };
    let (nh, nkv, hd, top_blk, ctx, layer, sk) = (16usize, 2usize, 256usize, 512usize, 4096usize, 1usize, 8usize);
    let mut r = Rng(4);
    for kv_q8 in [false, true] {
        let stride = if kv_q8 { 272 } else { 512 };
        let rows = 2 * ctx * 2 * nkv;
        let mut raw = vec![0u8; rows * stride];
        let mut kv = vec![0.0f32; rows * hd];
        for (i, row) in raw.chunks_mut(stride).enumerate() {
            let big = if i % 7 == 0 { 12.0 } else { 1.0 };
            for b in 0..8 {
                let d = f16::from_f32(big / 127.0 * (0.5 + r.unit()));
                if kv_q8 {
                    row[2 * b..2 * b + 2].copy_from_slice(&d.to_le_bytes());
                }
                for j in 0..32 {
                    let at = b * 32 + j;
                    // The kernels round the product to half, as the older ones do.
                    kv[i * hd + at] = if kv_q8 {
                        let c = (r.bits() % 255) as i32 - 127;
                        row[16 + at] = c as i8 as u8;
                        f16::from_f32(c as f32 * d.to_f32()).to_f32()
                    } else {
                        let v = f16::from_f32(r.sym(big));
                        row[2 * at..2 * at + 2].copy_from_slice(&v.to_le_bytes());
                        v.to_f32()
                    };
                }
            }
        }
        let b_kv = buf(&g, &raw);
        for (m, pos0, used, tree) in [
            (2usize, 0usize, 2usize, false), (8, 1, 8, true), (8, 30, 8, false), (8, 2040, 8, false), (8, 2044, 8, false), (4, 2050, 3, false), (8, 2047, 8, true),
            (8, 2052, 6, true), (8, 3001, 8, false), (8, 4088, 8, false), (4, 4090, 4, true),
        ] {
            for sharp in [1.0f32, 25.0] {
                let q: Vec<f32> = (0..m * nh * hd).map(|_| r.sym(sharp)).collect();
                let last = |t: usize| if tree { pos0 + used - 1 } else { pos0 + t };
                let pools = |t: usize| if tree { pos0 / 4 } else { (last(t) + 1) / 4 };
                let mut sel = vec![0u32; m * top_blk];
                for t in 0..m {
                    // Always the first and the last block, the others at random, in ascending order.
                    let n = pools(t);
                    if n > top_blk {
                        let mut skip = std::collections::HashSet::new();
                        while skip.len() < n - top_blk {
                            skip.insert(1 + r.bits() as usize % (n - 2));
                        }
                        let v: Vec<u32> = (0..n).filter(|b| !skip.contains(b)).map(|b| b as u32).collect();
                        sel[t * top_blk..][..top_blk].copy_from_slice(&v);
                    }
                }
                let (b_q, b_sel, b_f) = (buf(&g, &q), buf(&g, &sel), buf(&g, &frame(pos0, used, tree)));
                let (no, nl) = (m * sk * nh * hd, m * sk * nh * 2);
                let scale = 1.0 / (hd as f32).sqrt();
                let pc = PcQ4QsaDecXmx { layer: layer as u32, ctx: ctx as u32, n_head: nh as u32, n_kv: nkv as u32, top_blk: top_blk as u32, split_k: sk as u32, scale };
                let mut worst = [0.0f64; 2];
                for (which, worst) in worst.iter_mut().enumerate() {
                    let (o, ml) = (guarded(&g, no), guarded(&g, nl));
                    let p = if which == 0 { pipe_q4_qsa_dec_nax(&g, kv_q8, &b_q, &b_kv, &b_sel, &o, &ml, &b_f) } else { pipe_q4_qsa_dec_xmx(&g, 0, kv_q8, &b_q, &b_kv, &b_sel, &o, &ml, &b_f) }.unwrap();
                    let name = format!("attention q8={kv_q8} m={m} pos0={pos0} used={used} tree={tree} sharp={sharp}");
                    let out = stable(&g, &name, &p, bytemuck::bytes_of(&pc), sk as u32, (m * nkv) as u32, &[(&o, no), (&ml, nl)]);
                    let (o, ml) = (f32s(&out[0]), f32s(&out[1]));
                    for t in 0..used {
                        let n = pools(t);
                        let mut at: Vec<usize> = if n > top_blk { sel[t * top_blk..][..top_blk].iter().flat_map(|&b| (0..4).map(move |i| b as usize * 4 + i)).collect() } else { vec![] };
                        at.extend(if n > top_blk { n * 4 } else { 0 }..=last(t));
                        at.retain(|&p| !tree || p < pos0 || ancestors(t) >> (p - pos0) & 1 == 1);
                        for h in (t % 3..nh).step_by(3) {
                            let row = |p: usize, part: usize| &kv[(((layer * ctx + p) * 2 + part) * nkv + h / 8) * hd..][..hd];
                            let qh = &q[(t * nh + h) * hd..][..hd];
                            let s: Vec<f64> = at.iter().map(|&p| qh.iter().zip(row(p, 0)).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64).collect();
                            let top = s.iter().cloned().fold(f64::MIN, f64::max);
                            let total: f64 = s.iter().map(|v| (v - top).exp()).sum();
                            let part = |i: usize| (t * sk + i) * nh + h;
                            let best = (0..sk).filter(|&i| ml[part(i) * 2 + 1] > 0.0).map(|i| ml[part(i) * 2] as f64).fold(f64::MIN, f64::max);
                            let f = |i: usize| if ml[part(i) * 2 + 1] > 0.0 { (ml[part(i) * 2] as f64 - best).exp() } else { 0.0 };
                            let sum: f64 = (0..sk).map(|i| ml[part(i) * 2 + 1] as f64 * f(i)).sum();
                            for d in (0..hd).step_by(17) {
                                let want: f64 = at.iter().zip(&s).map(|(&p, v)| (v - top).exp() / total * row(p, 1)[d] as f64).sum();
                                let got: f64 = (0..sk).map(|i| o[part(i) * hd + d] as f64 * f(i)).sum::<f64>() / sum;
                                assert!(got.is_finite(), "{name} token {t} head {h}: {got}");
                                *worst = worst.max((got - want).abs());
                            }
                        }
                    }
                }
                eprintln!("attention q8={kv_q8} m={m} pos0={pos0} tree={tree} sharp={sharp}: worst error {:.1e}, older kernel {:.1e}", worst[0], worst[1]);
                assert!(worst[0] <= 1.5 * worst[1] + 1e-3, "attention q8={kv_q8} m={m} pos0={pos0} used={used} tree={tree} sharp={sharp}: {worst:?}");
            }
        }
    }
}

#[test]
fn index_scores_past_the_pool() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(5);
    // A context whose pool no threadgroup divides.
    let (ctx, layer, top_blk, hd) = (2088usize, 1usize, 512usize, 128usize);
    let mp = ctx / 4;
    let pool: Vec<f16> = (0..2 * mp * hd).map(|_| f16::from_f32(r.sym(2.0))).collect();
    let b_pool = buf(&g, &pool.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    for m in 2..=8usize {
        for (pos0, tree) in [(2045usize, false), (2052, true), (ctx - m, false), (2051 - m, false)] {
            let q: Vec<f32> = (0..m * 4 * hd).map(|_| r.sym(3.0)).collect();
            let (b_q, b_f, out) = (buf(&g, &q), buf(&g, &frame(pos0, m, tree)), guarded(&g, m * mp));
            let pc = PcQ4Qsa { op: QSA_OP_IDX_SCORE, layer: layer as u32, ctx: ctx as u32, n_head: 4, n_kv: 1, hd: hd as u32, n_rot: 0, top_blk: top_blk as u32, f0: 0.0, f1: 1.0 / (hd as f32).sqrt() };
            let p = pipe_q4_idx_score_verify_nax(&g, m as u32, &b_q, &b_pool, &out, &b_f).unwrap();
            let name = format!("index scores m={m} pos0={pos0} tree={tree}");
            let got = stable(&g, &name, &p, bytemuck::bytes_of(&pc), (mp as u32).div_ceil(32), 1, &[(&out, m * mp)]).remove(0);
            for t in 0..m {
                let n = if tree { pos0 / 4 } else { (pos0 + t + 1) / 4 };
                for b in 0..mp {
                    let v = got[t * mp + b];
                    if n <= top_blk || b >= n {
                        assert_eq!(v, 0xABAB_ABAB, "{name} token {t} block {b} is not in play");
                        continue;
                    }
                    let want: f64 = (0..4).map(|h| (0..hd).map(|i| q[(t * 4 + h) * hd + i] as f64 * pool[(layer * mp + b) * hd + i].to_f64()).sum::<f64>().max(0.0)).sum::<f64>() / (hd as f64).sqrt();
                    assert!((f32::from_bits(v) as f64 - want).abs() < 1e-5 * (1.0 + want), "{name} token {t} block {b}: got {}, want {want}", f32::from_bits(v));
                }
            }
        }
    }
}

fn pipe_route(g: &Gpu, m: usize, by_rows: bool, [l, w, s, t, i, rows]: [&Buf; 6]) -> Pipe {
    if by_rows { pipe_q4_route_verify_rows(g, m as u32, l, w, s, t, i, rows) } else { pipe_q4_route_verify(g, m as u32, l, w, s, t, i) }.unwrap()
}

#[test]
fn routing_extremes() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(6);
    // Tokens, whether the kernel is told which are in use, and which are not.
    let all_used = (2..=8usize).map(|m| (m, false, 0u32)).chain((1..=16).map(|m| (m, true, 0)));
    let some = [(1, 0x1), (4, 0x8), (4, 0xE), (5, 0x11), (8, 0xF0), (8, 0xEE), (8, 0xFF), (9, 0x1), (12, 0x0F0), (13, 0x1555), (16, 0xF0F0), (16, 0xFFFE), (16, 0xFFFF)];
    for (m, by_rows, unused) in all_used.chain(some.map(|(m, unused)| (m, true, unused))) {
        for style in 0..5 {
            let logits: Vec<f32> = (0..m * 256)
                .map(|i| match style {
                    0 => 0.0,                                                    // all equal: experts 0 to 7 for everyone
                    1 => if (i % 256) / 8 == i / 256 * 2 { 5.0 } else { -5.0 },  // no expert shared
                    2 => if i % 256 >= 248 { 80.0 } else { -80.0 + (i % 7) as f32 }, // the rest underflows
                    3 => (r.bits() % 3) as f32,
                    _ => r.sym(300.0),
                })
                .collect();
            let (mut chosen, mut w): (Vec<(usize, u32)>, Vec<f64>) = Default::default();
            for t in 0..m {
                let l = &logits[t * 256..][..256];
                let top = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
                // Scores that underflow in FP32 tie at zero, where the lower expert wins.
                let p: Vec<f64> = l.iter().map(|v| (*v as f64 - top).exp()).map(|v| if v < 1.2e-38 { 0.0 } else { v }).collect();
                let mut o: Vec<usize> = (0..256).collect();
                o.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
                if unused >> t & 1 == 1 {
                    w.extend([f64::NAN; 8]); // left alone
                    continue;
                }
                let sum: f64 = p.iter().sum();
                let picked: f64 = o[..8].iter().map(|&i| p[i] / sum).sum();
                for (i, &e) in o[..8].iter().enumerate() {
                    chosen.push((e, (t * 8 + i) as u32));
                    w.push(p[e] / sum / picked * 0.75);
                }
            }
            chosen.sort();
            let mut tab = vec![0u32];
            for (i, c) in chosen.iter().enumerate() {
                if i == 0 || chosen[i - 1].0 != c.0 {
                    tab.extend([c.0 as u32, i as u32, 0]);
                    tab[0] += 1;
                }
                *tab.last_mut().unwrap() += 1;
            }
            let n = m * 8;
            let (b_l, bw, bs, bt, bg) = (buf(&g, &logits), guarded(&g, n), guarded(&g, n), guarded(&g, 1 + 3 * n), guarded(&g, 8));
            let rows = buf(&g, &[0, 0, 0, !unused]);
            let p = pipe_route(&g, m, by_rows, [&b_l, &bw, &bs, &bt, &bg, &rows]);
            let name = format!("routing m={m} style={style} by_rows={by_rows} unused={unused:x}");
            let out = stable(&g, &name, &p, &q4_op_push(Q4_OP_ROUTE_VERIFY, 3, 0, 0, 0, 16 | 32 << 16, 0.75, 0.0), 1, 1, &[(&bw, n), (&bs, n), (&bt, 1 + 3 * n), (&bg, 8)]);
            assert_eq!(out[1][..chosen.len()], chosen.iter().map(|c| c.1).collect::<Vec<_>>(), "{name}");
            assert!(out[1][chosen.len()..].iter().chain(&out[2][tab.len()..]).all(|&w| w == 0xABAB_ABAB), "{name}: wrote for tokens not in use");
            assert_eq!(out[2][..tab.len()], tab, "{name}");
            assert_eq!([out[3][0], out[3][1], out[3][2], out[3][4], out[3][5], out[3][6]], [16, tab[0], 1, 32, tab[0], 1], "{name}");
            for (i, (a, b)) in f32s(&out[0]).iter().zip(&w).enumerate() {
                assert!(if b.is_nan() { a.to_bits() == 0xABAB_ABAB } else { (*a as f64 - b).abs() < 2e-5 }, "{name} weight {i}: got {a}, want {b}");
            }
        }
    }
}

/// Scores so close that the choice hangs on the rounding of a softmax: M=1 decode must choose alike.
#[test]
fn routing_near_ties_match_decode() {
    let Some(g) = gpu() else { return };
    let mut r = Rng(7);
    let mut other_expert = 0;
    let mut worst = 0.0f32;
    for (m, round) in (0..200).map(|i| ([8usize, 16][i / 4 % 2], i)) {
        let size = [1e-6f32, 1e-3, 1.0, 20.0][round % 4];
        let logits: Vec<f32> = (0..m * 256).map(|_| r.sym(size) + (round / 4) as f32).collect();
        let b_l = buf(&g, &logits);
        let d = buf(&g, &[0u32; 16]);
        let (w, slots, tab, grids) = (guarded(&g, m * 8), guarded(&g, m * 8), guarded(&g, 1 + 24 * m), guarded(&g, 8));
        let rows = buf(&g, &[u32::MAX]);
        let p = pipe_route(&g, m, m > 8, [&b_l, &w, &slots, &tab, &grids, &rows]);
        go(&g, &p, &q4_op_push(Q4_OP_ROUTE_VERIFY, 0, 0, 0, 0, 1 | 1 << 16, 1.0, 0.0), 1, 1);
        let (w, slots, tab) = (words(&g, &w, m * 8), words(&g, &slots, m * 8), words(&g, &tab, 1 + 24 * m));
        let mut got = vec![0u32; m * 8];
        for t in tab[1..1 + 3 * tab[0] as usize].chunks(3) {
            slots[t[1] as usize..][..t[2] as usize].iter().for_each(|&s| got[s as usize] = t[0]);
        }
        for t in 0..m {
            let row = buf(&g, &logits[t * 256..][..256]);
            let (ids, rw) = (guarded(&g, 8), guarded(&g, 8));
            let p = pipe_q4_op(&g, Q4_OP_ROUTER_TOP8, 1, &row, &d, &d, &ids, &rw, &d).unwrap();
            go(&g, &p, &q4_op_push(Q4_OP_ROUTER_TOP8, 256, 8, 0, 0, 4, 1.0, 0.0), 1, 1);
            let (ids, rw) = (words(&g, &ids, 8), words(&g, &rw, 8));
            other_expert += ids.iter().zip(&got[t * 8..]).filter(|(a, b)| a != b).count();
            worst = f32s(&rw).iter().zip(&f32s(&w)[t * 8..]).fold(worst, |a, (x, y)| a.max((x - y).abs()));
        }
    }
    assert!(other_expert == 0 && worst < 1e-6, "{other_expert} slots chose another expert than M=1; weights differ by up to {worst}");
}
