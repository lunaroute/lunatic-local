//! Metal kernel parity against plain CPU loops on synthetic data (Apple Silicon only).
#![cfg(all(feature = "vulkan", target_os = "macos"))]

use anyhow::Result;
use model::caramel_gpu::*;

/// FP32 activation arena + u32 aux buffer for the kernel tests.
struct Arena {
    a: vk::Buf,
    u: vk::Buf,
}
impl Arena {
    fn new(gpu: &vk::Gpu) -> Result<Self> {
        Ok(Self { a: alloc_f32(gpu, 4 << 20)?, u: alloc_u32(gpu, 4096)? })
    }
    fn put(&self, gpu: &vk::Gpu, off: usize, v: &[f32]) -> Result<()> {
        write_f32_at(gpu, &self.a, off, v)
    }
    fn get(&self, gpu: &vk::Gpu, off: usize, len: usize) -> Result<Vec<f32>> {
        read_f32_at(gpu, &self.a, off, len)
    }
}

fn gpu_or_skip() -> Option<vk::Gpu> {
    match vk::Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: no Metal device ({e})");
            None
        }
    }
}

/// Small deterministic generator for weights and activations.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (((self.next() >> 40) as f32 / (1u64 << 24) as f32).max(1e-6), (self.next() >> 40) as f32 / (1u64 << 24) as f32);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    fn bf16_bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|_| half::bf16::from_f32(self.normal() * 0.3).to_bits().to_le_bytes())
            .collect()
    }
}

fn bf(bytes: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32) << 16)
}

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n: f32 = b.iter().map(|y| y * y).sum();
    (d / n.max(1e-20)).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn cpu_linear(x: &[f32], w: &[u8], bias: Option<&[f32]>, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; m * n];
    for mi in 0..m {
        for row in 0..n {
            let mut acc = bias.map(|b| b[row]).unwrap_or(0.0);
            for j in 0..k {
                acc += x[mi * k + j] * bf(w, row * k + j);
            }
            out[mi * n + row] = acc;
        }
    }
    out
}

/// Threadgroups for the linear op: 8 output rows per group when M == 1, else 64.
fn linear_groups(m: usize, n: usize) -> u32 {
    (n as u32).div_ceil(if m == 1 { 8 } else { 32 })
}

#[test]
fn linear_matches_cpu_for_m_1_4_11_22_88() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(7);
    let ar = Arena::new(&gpu)?;
    let mut failures = 0;
    let cases = [(1usize, 2048usize, 2048usize), (4, 64, 1024), (4, 1024, 1024), (8, 64, 1024), (11, 1024, 4096), (22, 1024, 2560), (44, 1024, 2048), (44, 1024, 2560), (88, 1024, 2048), (22, 1024, 64), (44, 1024, 64), (44, 1024, 256), (8, 64, 1024)];
    for (m, k, n) in cases {
        let x: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let w = rng.bf16_bytes(n * k);
        let bias: Vec<f32> = (0..n).map(|_| rng.normal() * 0.1).collect();
        let (xo, bo, oo) = (0, 1 << 20, 1 << 19);
        ar.put(&gpu, xo, &x)?;
        ar.put(&gpu, bo, &bias)?;
        let wb = upload_bytes(&gpu, &w)?;
        for with_bias in [false, true] {
            let pipe = compile_op(&gpu, COps::Linear, &[&ar.a, &wb, &ar.a], "")?;
            let mut p = CaramelParams::new(k, n, m, with_bias as usize);
            p.o0 = xo as u32;
            p.o1 = oo as u32;
            p.o2 = bo as u32;
            p.n4 = k as u32;
            p.n5 = n as u32;
            let (gx, gy) = linear_grid(m, k, n);
    gpu.run_items(&[dispatch2(&pipe, &p, gx, gy, true)], 1)?;
            let got = ar.get(&gpu, oo, m * n)?;
            let want = cpu_linear(&x, &w, with_bias.then_some(&bias), m, k, n);
            let (e, mx) = (rel_rms(&got, &want), max_abs(&got, &want));
            eprintln!("linear m={m} k={k} n={n} bias={with_bias}: rel-rms {e:.2e} max {mx:.2e}");
            if e > 1e-3 {
                for (mi, row) in got.chunks(n).take(4).enumerate() {
                    let wr = &want[mi * n..(mi + 1) * n];
                    let bad: Vec<usize> = (0..n).filter(|&j| (row[j] - wr[j]).abs() > 1e-2 * (1.0 + wr[j].abs())).take(6).collect();
                    eprintln!("  row {mi}: bad cols {bad:?} (got {:?} want {:?})", &row[..3], &wr[..3]);
                }
            }
            if e >= 1e-3 { eprintln!("  FAIL m={m} k={k} n={n}"); failures += 1; }
        }
    }
    assert_eq!(failures, 0);
    Ok(())
}

#[test]
fn rmsnorm_matches_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(11);
    let ar = Arena::new(&gpu)?;
    let (m, h) = (5usize, 2048usize);
    let x: Vec<f32> = (0..m * h).map(|_| rng.normal()).collect();
    let w = rng.bf16_bytes(h);
    ar.put(&gpu, 0, &x)?;
    let wb = upload_bytes(&gpu, &w)?;
    let pipe = compile_op(&gpu, COps::Rmsnorm, &[&ar.a, &wb], "")?;
    let mut p = CaramelParams::new(h, 0, m, 0);
    p.f0 = 1e-5;
    gpu.run_items(&[dispatch(&pipe, &p, m as u32)], 1)?;
    let got = ar.get(&gpu, 0, m * h)?;
    let want: Vec<f32> = x
        .chunks(h)
        .flat_map(|row| {
            let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ss + 1e-5).sqrt();
            row.iter().enumerate().map(|(i, v)| v * inv * bf(&w, i)).collect::<Vec<_>>()
        })
        .collect();
    let e = rel_rms(&got, &want);
    eprintln!("rmsnorm rel-rms {e:.2e}");
    assert!(e < 1e-6, "{e}");
    Ok(())
}

#[test]
fn rope_write_and_attn_match_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(13);
    let ar = Arena::new(&gpu)?;
    let ext = vec![1.0f32; 64];
    let (cos, sin) = model::caramel::tables::rope_table(600, 128, 10000.0, &ext)?;
    let (cb, sb) = (upload_f32(&gpu, &cos)?, upload_f32(&gpu, &sin)?);
    // Arena layout: q at 0, k at 1<<18, v at 1<<17, kc at 1<<20, vc at 1<<21, out at 1<<16 (sizes: 512 slots x 256).
    let (qo, ko, vo, kco, vco, oo, uo) = (0usize, 1 << 18, 1 << 17, 1 << 20, 1 << 21, 1 << 16, 64usize);
    for (m, first_slot) in [(1usize, 73usize), (5, 10)] {
        let q: Vec<f32> = (0..m * 2048).map(|_| rng.normal()).collect();
        let k: Vec<f32> = (0..m * 256).map(|_| rng.normal()).collect();
        let v: Vec<f32> = (0..m * 256).map(|_| rng.normal()).collect();
        let slots: Vec<u32> = (0..m).map(|i| (first_slot + i) as u32).collect();
        let mut kc: Vec<f32> = (0..512 * 256).map(|_| rng.normal()).collect();
        let mut vc: Vec<f32> = (0..512 * 256).map(|_| rng.normal()).collect();
        let kc_host = kc.clone();
        ar.put(&gpu, qo, &q)?;
        ar.put(&gpu, ko, &k)?;
        ar.put(&gpu, vo, &v)?;
        // Separate cache buffers, as the engine uses them (one offset for both).
        let (kcb, vcb) = (upload_f32(&gpu, &kc)?, upload_f32(&gpu, &vc)?);
        let (kco, vco) = (0usize, 0usize);
        write_u32_at(&gpu, &ar.u, uo, &slots)?;
        let rope = compile_op(&gpu, COps::Rope, &[&ar.a, &cb, &sb, &ar.u], "")?;
        let write = compile_op(&gpu, COps::KvWrite, &[&ar.a, &kcb, &vcb, &ar.u], "")?;
        let attn = compile_op(&gpu, COps::Attn, &[&ar.a, &kcb, &vcb, &ar.u], "")?;
        let pr = CaramelParams::new(m, 0, 0, 0).offsets(qo, ko, uo, 0, 0);
        let pw = CaramelParams::new(0, 0, 0, 0).offsets(ko, vo, kco, vco, uo);
        let pa = CaramelParams::new(m, 0, 0, 0).offsets(qo, kco, oo, vco, uo);
        gpu.run_items(&[dispatch(&rope, &pr, (m * 18) as u32), dispatch(&write, &pw, m as u32), dispatch(&attn, &pa, (m * 16) as u32)], 1)?;
        let got = ar.get(&gpu, oo, m * 2048)?;
        let kslot = read_f32_at(&gpu, &kcb, first_slot * 256, m * 256)?;
        let vslot = read_f32_at(&gpu, &vcb, first_slot * 256, m * 256)?;
        eprintln!("slots buffer {:?}", read_f32_at(&gpu, &kcb, 0, 4)?);
        let _ = &kcb;
        let q_rope = ar.get(&gpu, qo, m * 2048)?;
        let k_rope = ar.get(&gpu, ko, m * 256)?;
        let rope_row = |v: &mut [f32], pos: usize| {
            for i in 0..64 {
                let (a, b) = (v[i], v[i + 64]);
                v[i] = a * cos[pos * 128 + i] - b * sin[pos * 128 + i];
                v[i + 64] = b * cos[pos * 128 + i] + a * sin[pos * 128 + i];
            }
        };
        let mut qw = q.clone();
        let mut kw = k.clone();
        for i in 0..m {
            for h in 0..16 {
                rope_row(&mut qw[i * 2048 + h * 128..i * 2048 + h * 128 + 128], slots[i] as usize);
            }
            for h in 0..2 {
                rope_row(&mut kw[i * 256 + h * 128..i * 256 + h * 128 + 128], slots[i] as usize);
            }
            kc[slots[i] as usize * 256..slots[i] as usize * 256 + 256].copy_from_slice(&kw[i * 256..(i + 1) * 256]);
            vc[slots[i] as usize * 256..slots[i] as usize * 256 + 256].copy_from_slice(&v[i * 256..(i + 1) * 256]);
        }
        assert!(rel_rms(&q_rope, &qw) < 1e-6 && rel_rms(&k_rope, &kw) < 1e-6, "rope");
        {
            let krow: Vec<f32> = (0..m).flat_map(|i| kw[i * 256..(i + 1) * 256].iter().copied()).collect();
            let vrow: Vec<f32> = (0..m).flat_map(|i| v[i * 256..(i + 1) * 256].iter().copied()).collect();
            let orig_k: Vec<f32> = kc_host[first_slot * 256..first_slot * 256 + m * 256].to_vec();
        eprintln!("cache k slot (first {} rows) rel-rms {:.3e}; v {:.3e}; kslot vs original random {:.3e}; kslot[:3] {:?} kw[:3] {:?}", m, rel_rms(&kslot, &krow[..m * 256].to_vec()), rel_rms(&vslot, &vrow[..m * 256].to_vec()), rel_rms(&kslot, &orig_k), &kslot[..3], &kw[..3]);
        }
        let mut want = vec![0.0; m * 2048];
        for i in 0..m {
            for h in 0..16 {
                let kh = h / 8;
                let qr = &qw[i * 2048 + h * 128..i * 2048 + h * 128 + 128];
                let n = slots[i] as usize + 1;
                let mut scores = vec![0.0; n];
                for (j, sc) in scores.iter_mut().enumerate() {
                    let kr = &kc[j * 256 + kh * 128..j * 256 + kh * 128 + 128];
                    *sc = qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() / 128f32.sqrt();
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let tot: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
                for t in 0..128 {
                    want[i * 2048 + h * 128 + t] = (0..n).map(|j| ((scores[j] - mx).exp() / tot) * vc[j * 256 + kh * 128 + t]).sum();
                }
            }
        }
        let e = rel_rms(&got, &want);
        eprintln!("attention m={m}: rel-rms {e:.2e}");
        assert!(e < 1e-5, "attention m={m}: {e}");
    }
    Ok(())
}

#[test]
fn elementwise_ops_match_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(17);
    let ar = Arena::new(&gpu)?;
    let n = 22usize * 4096;
    let (go, uo, oo) = (0usize, 1 << 20, 1 << 19);
    let gate: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
    let up: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
    ar.put(&gpu, go, &gate)?;
    ar.put(&gpu, uo, &up)?;
    let swiglu = compile_op(&gpu, COps::Swiglu, &[&ar.a], "")?;
    let add = compile_op(&gpu, COps::Add, &[&ar.a], "")?;
    let silu = compile_op(&gpu, COps::Silu, &[&ar.a], "")?;
    let fsq = compile_op(&gpu, COps::Fsq, &[&ar.a], "")?;
    let p = CaramelParams::new(22, 4096, 0, 0);
    let g = (n as u32).div_ceil(256);
    let mut pf = CaramelParams::new(n, 0, 0, 0);
    pf.f0 = 9.0;
    gpu.run_items(&[
        dispatch(&swiglu, &p.offsets(go, uo, oo, 0, 0), g),
        dispatch(&add, &p.offsets(go, uo, 0, 0, 0), g),
        dispatch(&silu, &CaramelParams::new(n, 0, 0, 0).offsets(uo, 0, 0, 0, 0), g),
        dispatch(&fsq, &pf.offsets(go, 0, 0, 0, 0), g),
    ], 1)?;
    let sw = ar.get(&gpu, oo, n)?;
    let want_sw: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
    assert!(rel_rms(&sw, &want_sw) < 1e-6, "swiglu");
    let got_g = ar.get(&gpu, go, n)?;
    let got_u = ar.get(&gpu, uo, n)?;
    let want_g: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| {
        let v = (((*g + u).tanh() * 9.0).round() / 9.0).clamp(-1.0, 1.0);
        let bits = v.to_bits();
        f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
    }).collect();
    let want_u: Vec<f32> = up.iter().map(|u| u / (1.0 + (-u).exp())).collect();
    let (eg, eu) = (max_abs(&got_g, &want_g), rel_rms(&got_u, &want_u));
    eprintln!("fsq max |diff| {eg:.2e}, silu rel-rms {eu:.2e}");
    assert!(eg == 0.0 && eu < 1e-6, "fsq {eg} silu {eu}");
    Ok(())
}

#[test]
fn flow_update_seq_build_and_embed_match_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(19);
    let ar = Arena::new(&gpu)?;
    let b = 2usize;
    let (xo, po, no, dsto, muo, tbo, condo, xpo, eo, cato) = (0usize, 1 << 12, 1 << 11, 1 << 14, 1 << 15, 1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20);
    let x: Vec<f32> = (0..b * 256).map(|_| rng.normal()).collect();
    let pos: Vec<f32> = (0..b * 256).map(|_| rng.normal()).collect();
    let neg: Vec<f32> = (0..b * 256).map(|_| rng.normal()).collect();
    ar.put(&gpu, xo, &x)?;
    ar.put(&gpu, po, &pos)?;
    ar.put(&gpu, no, &neg)?;
    let upd = compile_op(&gpu, COps::FlowUpdate, &[&ar.a, &ar.u], "")?;
    // Velocity rows: [pos(B) | neg(B)] each [4][64] per take at row stride 11*64, outputs at tokens 7..10.
    let (sxo, svo, sch) = (xo, 1 << 12, 1 << 13);
    let stride = 11 * 64;
    let mut vel: Vec<f32> = vec![0.0; 2 * b * stride];
    for bb in 0..b {
        for i in 0..256 {
            vel[bb * stride + 7 * 64 + i] = pos[bb * 256 + i];
            vel[(b + bb) * stride + 7 * 64 + i] = neg[bb * 256 + i];
        }
    }
    ar.put(&gpu, svo, &vel)?;
    ar.put(&gpu, sch, &[1.4f32, 0.03])?;
    write_u32_at(&gpu, &ar.u, 7, &[0u32])?;
    let mut p = CaramelParams::new(b, stride, 0, 7).offsets(sxo, svo, 0, 0, 0);
    p.n4 = sch as u32;
    p.n5 = (7 * 64) as u32;
    gpu.run_items(&[dispatch(&upd, &p, b as u32)], 1)?;
    let got = ar.get(&gpu, sxo, b * 256)?;
    let want: Vec<f32> = (0..b)
        .flat_map(|bb| {
            let (pr, nr) = (&pos[bb * 256..(bb + 1) * 256], &neg[bb * 256..(bb + 1) * 256]);
            let st: f32 = pr.iter().zip(nr).map(|(a, c)| a * c).sum::<f32>() / (nr.iter().map(|c| c * c).sum::<f32>() + 1e-8);
            x[bb * 256..(bb + 1) * 256].iter().zip(pr).zip(nr).map(|((&xv, &pv), &nv)| { let base = nv * st; xv - 0.03 * (base + 1.4 * (pv - base)) }).collect::<Vec<_>>()
        })
        .collect();
    let e = rel_rms(&got, &want);
    eprintln!("flow update rel-rms {e:.2e}");
    assert!(e < 1e-6, "{e}");
    // Seq build.
    let h = 1024usize;
    let mu: Vec<f32> = (0..b * 2 * h).map(|_| rng.normal()).collect();
    let t_emb: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
    let cond: Vec<f32> = (0..b * 4 * h).map(|_| rng.normal()).collect();
    let xp: Vec<f32> = (0..b * 4 * h).map(|_| rng.normal()).collect();
    ar.put(&gpu, muo, &mu)?;
    ar.put(&gpu, tbo, &t_emb)?;
    ar.put(&gpu, condo, &cond)?;
    ar.put(&gpu, xpo, &xp)?;
    let sb = compile_op(&gpu, COps::SeqBuild, &[&ar.a, &ar.u], "")?;
    // Two time rows; step index 1 selects the second.
    let mut tb = t_emb.clone();
    tb.extend(t_emb.iter().map(|v| v * 2.0));
    ar.put(&gpu, tbo, &tb)?;
    write_u32_at(&gpu, &ar.u, 9, &[1u32])?;
    let mut ps = CaramelParams::new(b, h, 0, 9).offsets(dsto, muo, tbo, condo, xpo);
    ps.n3 = 9;
    gpu.run_items(&[dispatch(&sb, &ps, (2 * b * 11) as u32)], 1)?;
    let got = ar.get(&gpu, dsto, 2 * b * 11 * h)?;
    for r in 0..2 * b {
        let bb = if r < b { r } else { r - b };
        for tok in 0..11 {
            let g = &got[(r * 11 + tok) * h..(r * 11 + tok + 1) * h];
            let want: Vec<f32> = match tok {
                t if t < 2 => if r < b { mu[(bb * 2 + t) * h..(bb * 2 + t + 1) * h].to_vec() } else { vec![0.0; h] },
                2 => t_emb.iter().map(|v| v * 2.0).collect(),
                t if t < 7 => cond[(bb * 4 + t - 3) * h..(bb * 4 + t - 3 + 1) * h].to_vec(),
                t => xp[(bb * 4 + t - 7) * h..(bb * 4 + t - 7 + 1) * h].to_vec(),
            };
            assert!(rel_rms(g, &want) < 1e-6, "seq row {r} tok {tok}");
        }
    }
    // Embed + concat.
    let embed = rng.bf16_bytes(50 * h);
    let ids = vec![3u32, 17, 49];
    let eb = upload_bytes(&gpu, &embed)?;
    write_u32_at(&gpu, &ar.u, 0, &ids)?;
    let emb = compile_op(&gpu, COps::Embed, &[&ar.a, &eb, &ar.u], "")?;
    gpu.run_items(&[dispatch(&emb, &CaramelParams::new(h, 0, 3, 0).offsets(eo, 0, 0, 0, 0), 3)], 1)?;
    let got = ar.get(&gpu, eo, 3 * h)?;
    for (i, id) in ids.iter().enumerate() {
        let want: Vec<f32> = (0..h).map(|j| bf(&embed, *id as usize * h + j)).collect();
        assert!(rel_rms(&got[i * h..(i + 1) * h], &want) < 1e-6);
    }
    let cat = compile_op(&gpu, COps::Concat2, &[&ar.a], "")?;
    gpu.run_items(&[dispatch(&cat, &CaramelParams::new(3, 1, h, 0).offsets(eo, tbo, cato, 0, 0), 5)], 1)?;
    let got = ar.get(&gpu, cato, 5 * h)?;
    assert_eq!(&got[3 * h..4 * h], &t_emb[..]);
    assert!(rel_rms(&got[..3 * h], &ar.get(&gpu, eo, 3 * h)?) < 1e-6);
    Ok(())
}

#[test]
fn linear_bench() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(7);
    for (m, k, n) in [(22usize, 1024usize, 4096usize), (22, 4096, 1024), (88, 1024, 4096), (88, 1024, 2048), (88, 1024, 256), (88, 4096, 1024), (1, 2048, 2048), (1, 2048, 256), (15, 2048, 2048), (15, 2048, 8192)] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let w = rng.bf16_bytes(n * k);
        let ar = Arena::new(&gpu)?;
        ar.put(&gpu, 0, &x)?;
        let wb = upload_bytes(&gpu, &w)?;
        let pipe = compile_op(&gpu, COps::Linear, &[&ar.a, &wb, &ar.a], "")?;
        let (gx, gy) = linear_grid(m, k, n);
        let mut p = CaramelParams::new(k, n, m, 0).offsets(0, m * k, 0, 0, 0);
        p.n4 = k as u32;
        p.n5 = n as u32;
        let ms_f32 = gpu.run_items(&[dispatch2(&pipe, &p, gx, gy, true)], 20)? * 1e3;
        let got = ar.get(&gpu, m * k, m * n)?;
        let want = cpu_linear(&x, &w, None, m, k, n);
        assert!(rel_rms(&got, &want) < 1e-3, "linear f32 m={m} k={k} n={n}");
        // Also benchmark & verify packed half (f16) activation path (n3 = 4).
        let x_h: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let x_h_f32: Vec<f32> = x_h.chunks_exact(2).map(|c| f32::from_bits((c[0] as u32) | ((c[1] as u32) << 16))).collect();
        ar.put(&gpu, 0, &x_h_f32)?;
        let mut p_h = CaramelParams::new(k, n, m, 4).offsets(0, m * k, 0, 0, 0);
        p_h.n4 = k as u32;
        p_h.n5 = n as u32;
        let ms_h = gpu.run_items(&[dispatch2(&pipe, &p_h, gx, gy, true)], 20)? * 1e3;
        let got_h = ar.get(&gpu, m * k, m * n)?;
        assert!(rel_rms(&got_h, &want) < 2e-3, "linear f16 m={m} k={k} n={n} err={}", rel_rms(&got_h, &want));
        let gflops = 2.0 * m as f64 * k as f64 * n as f64 / 1e9;
        eprintln!("linear m={m:2} k={k:4} n={n:4}: f32 {ms_f32:.3} ms ({:.0} GF/s) | f16 {ms_h:.3} ms ({:.0} GF/s)", gflops / (ms_f32 / 1e3), gflops / (ms_h / 1e3));
    }
    Ok(())
}



#[test]
fn attention_groups_rows_into_sequences() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut rng = Rng(31);
    let ar = Arena::new(&gpu)?;
    let (rows, per_seq) = (44usize, 11usize);
    let qo = 0usize;
    let (kvo, vo, oo) = (1 << 18, 1 << 19, 1 << 20);
    let q: Vec<f32> = (0..rows * 2048).map(|_| rng.normal()).collect();
    let keys: Vec<f32> = (0..rows * 256).map(|_| rng.normal()).collect();
    ar.put(&gpu, qo, &q)?;
    ar.put(&gpu, kvo, &keys)?;
    ar.put(&gpu, vo, &keys)?;
    let max_aux = 64usize;
    write_u32_at(&gpu, &ar.u, max_aux, &vec![10u32; rows])?;
    let attn = compile_op(&gpu, COps::Attn, &[&ar.a, &ar.a, &ar.a, &ar.u], "")?;
    let p = CaramelParams::new(rows, per_seq * 256, per_seq, 0).offsets(qo, kvo, oo, vo, max_aux);
    gpu.run_items(&[dispatch(&attn, &p, (rows * 16) as u32)], 1)?;
    let got = ar.get(&gpu, oo, rows * 2048)?;
    let mut want = vec![0.0; rows * 2048];
    for m in 0..rows {
        let s = m / per_seq;
        for h in 0..16 {
            let kh = h / 8;
            let qr = &q[m * 2048 + h * 128..m * 2048 + h * 128 + 128];
            let sc: Vec<f32> = (0..per_seq).map(|j| {
                let kr = &keys[(s * per_seq + j) * 256 + kh * 128..(s * per_seq + j) * 256 + kh * 128 + 128];
                qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() / 128f32.sqrt()
            }).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let tot: f32 = sc.iter().map(|v| (v - mx).exp()).sum();
            for t in 0..128 {
                want[m * 2048 + h * 128 + t] = (0..per_seq).map(|j| ((sc[j] - mx).exp() / tot) * keys[(s * per_seq + j) * 256 + kh * 128 + t]).sum();
            }
        }
    }
    let e = rel_rms(&got, &want);
    eprintln!("grouped attention (44 rows, 4 x 11 keys): rel-rms {e:.2e}");
    assert!(e < 1e-5, "{e}");
    Ok(())
}
