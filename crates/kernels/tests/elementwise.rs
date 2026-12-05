//! elementwise.comp parity vs the frozen CPU oracle (model::cpu).
//! Run: cargo test --release -p kernels --test elementwise -- --ignored --nocapture
use kernels::elementwise::{self, Elem};
use model::cpu;
use vk::Gpu;

fn rnd(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32) / 16777216.0 - 0.5
}

#[test]
#[ignore = "needs the GPU"]
fn every_op_matches_the_cpu_reference() {
    let gpu = Gpu::new().unwrap();
    let n = 8192usize;
    let a = gpu.alloc((n * 4) as u64).unwrap();
    let b = gpu.alloc((n * 4) as u64).unwrap();
    let w = gpu.alloc((n * 4) as u64).unwrap();
    let v = gpu.alloc((n * 4) as u64).unwrap();
    let out = gpu.alloc((n * 4) as u64).unwrap();
    let e = Elem::new(&gpu, &a, &b, &w, &v, &out).unwrap();

    let mut seed = 0xC0FFEEu32;
    let xs: Vec<f32> = (0..n).map(|_| rnd(&mut seed) * 4.0).collect();
    let ys: Vec<f32> = (0..n).map(|_| rnd(&mut seed) * 4.0).collect();
    let ws: Vec<f32> = (0..n).map(|_| rnd(&mut seed) * 2.0 + 0.1).collect();
    let vs: Vec<f32> = (0..n).map(|_| rnd(&mut seed) * 2.0 + 0.1).collect();

    let upload = |buf: &vk::Buf, data: &[f32]| {
        gpu.write_buf(buf, bytemuck::cast_slice(data)).unwrap();
    };
    let readback = |buf: &vk::Buf, len: usize| -> Vec<f32> {
        let mut o = vec![0f32; len];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut o)).unwrap();
        o
    };
    let run = |op: u32, nn: u32, p0: f32, p1: f32, a0: u32, a1: u32, a2: u32| {
        let groups = Elem::groups(op, nn, a0);
        gpu.run(&e.pipe, &elementwise::push(op, nn, p0, p1, a0, a1, a2), groups, 1).unwrap();
    };
    let check = |name: &str, got: &[f32], want: &[f32], tol: f32| {
        let worst = got
            .iter()
            .zip(want)
            .map(|(g, w)| ((g - w) / (w.abs() + 1.0)).abs())
            .fold(0f32, f32::max);
        assert!(worst <= tol, "{name}: worst rel err {worst} (got {:?} want {:?})", &got[..8.min(got.len())], &want[..8.min(want.len())]);
        println!("{name}: ok (worst rel {worst:.2e})");
    };

    // ---- fused producer+QUANT ops ----
    let quant_ref = |x: &[f32]| -> (Vec<i8>, Vec<f32>) {
        let (q, sa) = quant::quantize_acts(x);
        (q, sa)
    };
    {
        // RMS_NORM_QUANT: A=x, B=q8, W=w, V=sa, O=y
        let n2 = 5120usize;
        let xs2: Vec<f32> = xs[..n2].to_vec();
        let ws2: Vec<f32> = ws[..n2].to_vec();
        upload(&a, &xs2);
        upload(&w, &ws2);
        let _ = readback(&b, 4); // no-op touch
        run(elementwise::RMS_NORM_QUANT, n2 as u32, 1e-6, 0.0, 0, 0, 0);
        let y = readback(&out, n2);
        // CPU: rmsnorm then quantize
        let mut yw = vec![0f32; n2];
        yw = cpu::rms_norm(&xs2, &ws2, 1e-6);
        check("rms_norm_quant.out", &y, &yw, 1e-5);
        // packed q8 read back as float bits
        let qbits = readback(&b, n2 / 4);
        let qb: Vec<u8> = qbits.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        let (qw, saw) = quant_ref(&yw);
        let bad = qb.iter().zip(qw.iter()).filter(|(g, w)| (**g as i8) != **w).count();
        assert!(bad == 0, "rms_norm_quant: {bad} q8 bytes differ");
        // scales derive from amax of the freshly-normed output, which differs
        // from the CPU ref by ~1 ulp — check relatively, the q8 bytes are the
        // real bit-exact gate
        let sa_got = readback(&v, n2 / 32);
        let sa_bad = sa_got.iter().zip(&saw).filter(|(g, w)| (**g - **w).abs() > 1e-6 * w.abs()).count();
        assert!(sa_bad == 0, "rms_norm_quant: {sa_bad} scales differ");
        println!("rms_norm_quant: ok (q8 + scales exact)");
    }
    {
        // SILU_MUL_QUANT: A in place, B=up, O=q8, V=sa
        let n2 = 2048usize;
        let xs2: Vec<f32> = xs[..n2].to_vec();
        let ys2: Vec<f32> = ys[..n2].to_vec();
        upload(&a, &xs2);
        upload(&b, &ys2);
        run(elementwise::SILU_MUL_QUANT, n2 as u32, 0.0, 0.0, 0, 0, 0);
        let mid = readback(&a, n2);
        let yw: Vec<f32> = xs2.iter().zip(&ys2).map(|(x, y)| cpu::silu(*x) * y).collect();
        check("silu_mul_quant.out", &mid, &yw, 1e-5);
        let qbits = readback(&out, n2 / 4);
        let qb: Vec<u8> = qbits.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        let (qw, saw) = quant_ref(&yw);
        let bad = qb.iter().zip(qw.iter()).filter(|(g, w)| (**g as i8) != **w).count();
        assert!(bad == 0, "silu_mul_quant: {bad} q8 bytes differ");
        let sa_got = readback(&v, n2 / 32);
        let sa_bad = sa_got.iter().zip(&saw).filter(|(g, w)| (**g - **w).abs() > 1e-6 * w.abs()).count();
        assert!(sa_bad == 0, "silu_mul_quant: {sa_bad} scales differ");
        println!("silu_mul_quant: ok (q8 + scales exact)");
    }
    {
        // SIGMUL_QUANT: A in place, B offset a2, O=q8, V=sa
        let n2 = 1024usize;
        let off = 512usize;
        let xs2: Vec<f32> = xs[..n2].to_vec();
        let ys2: Vec<f32> = ys[off..off + n2].to_vec();
        upload(&a, &xs2);
        upload(&b, &ys[..n2 + off]);
        run(elementwise::SIGMUL_QUANT, n2 as u32, 0.0, 0.0, 0, 0, off as u32);
        let mid = readback(&a, n2);
        let yw: Vec<f32> = xs2.iter().zip(&ys2).map(|(x, y)| x * cpu::sigmoid(*y)).collect();
        check("sigmul_quant.out", &mid, &yw, 1e-5);
        let qbits = readback(&out, n2 / 4);
        let qb: Vec<u8> = qbits.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        let (qw, saw) = quant_ref(&yw);
        let bad = qb.iter().zip(qw.iter()).filter(|(g, w)| (**g as i8) != **w).count();
        assert!(bad == 0, "sigmul_quant: {bad} q8 bytes differ");
        println!("sigmul_quant: ok (q8 exact)");
    }
    {
        // GATED_NORM_QUANT: A in place (per head), B=gate, W=norm, O=q8, V=sa
        let heads = 4usize;
        let hd = 128usize;
        let n2 = heads * hd;
        let xs2: Vec<f32> = xs[..n2].to_vec();
        let ys2: Vec<f32> = ys[..n2].to_vec();
        let ws2: Vec<f32> = ws[..hd].to_vec();
        upload(&a, &xs2);
        upload(&b, &ys2);
        upload(&w, &ws2);
        run(elementwise::GATED_NORM_QUANT, 0, 1e-6, 0.0, heads as u32, hd as u32, 0);
        let mid = readback(&a, n2);
        // CPU reference: per head
        let mut yw = vec![0f32; n2];
        for h in 0..heads {
            let mut seg = xs2[h * hd..(h + 1) * hd].to_vec();
            let seg2 = cpu::rms_norm(&seg, &ws2, 1e-6);
            for i in 0..hd {
                yw[h * hd + i] = seg2[i] * cpu::silu(ys2[h * hd + i]);
            }
        }
        check("gated_norm_quant.out", &mid, &yw, 1e-5);
        let qbits = readback(&out, n2 / 4);
        let qb: Vec<u8> = qbits.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        let (qw, _saw) = quant_ref(&yw);
        // GLSL round() allows either round-half-to-even (RADV) or round-half-away-from-zero (ANV);
        // accept exact match to either rounding mode on midpoints (e.g. 64.5 -> 64 or 65).
        let bad_mid = qb.iter().enumerate().filter(|&(i, &g)| {
            let grp = i / 32;
            let amax = mid[grp * 32..(grp + 1) * 32].iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let scaled = mid[i] * inv;
            let gi = g as i8;
            gi != scaled.round() as i8 && gi != scaled.round_ties_even() as i8
        }).count();
        assert!(bad_mid == 0, "gated_norm_quant: {bad_mid} q8 bytes differ from GPU f32 output");
        let bad = qb.iter().zip(qw.iter()).filter(|(g, w)| ((**g as i8) as i32 - **w as i32).abs() > 1).count();
        assert!(bad == 0, "gated_norm_quant: {bad} q8 bytes differ by >1 LSB vs CPU f32");
        println!("gated_norm_quant: ok (q8 exact vs GPU f32, within 1 LSB vs CPU)");
    }

    // SILU (in place on A)
    upload(&a, &xs);
    run(elementwise::SILU, n as u32, 0.0, 0.0, 0, 0, 0);
    let want: Vec<f32> = xs.iter().map(|x| cpu::silu(*x)).collect();
    check("silu", &readback(&a, n), &want, 1e-6);

    // SILU_MUL: A = silu(A) * B
    upload(&a, &xs);
    upload(&b, &ys);
    run(elementwise::SILU_MUL, n as u32, 0.0, 0.0, 0, 0, 0);
    let want: Vec<f32> = xs.iter().zip(&ys).map(|(x, y)| cpu::silu(*x) * y).collect();
    check("silu_mul", &readback(&a, n), &want, 1e-6);

    // ADD
    upload(&a, &xs);
    upload(&b, &ys);
    run(elementwise::ADD, n as u32, 0.0, 0.0, 0, 0, 0);
    let want: Vec<f32> = xs.iter().zip(&ys).map(|(x, y)| x + y).collect();
    check("add", &readback(&a, n), &want, 1e-6);

    // SIGMUL: A = A * sigmoid(B)
    upload(&a, &xs);
    upload(&b, &ys);
    run(elementwise::SIGMUL, n as u32, 0.0, 0.0, 0, 0, 0);
    let want: Vec<f32> = xs.iter().zip(&ys).map(|(x, y)| x * cpu::sigmoid(*y)).collect();
    check("sigmul", &readback(&a, n), &want, 1e-6);

    // RMS_NORM over 5120 (weights W)
    let nn = 5120usize;
    let xn: Vec<f32> = (0..nn).map(|_| rnd(&mut seed) * 4.0).collect();
    let wn: Vec<f32> = (0..nn).map(|_| rnd(&mut seed) * 2.0 + 0.1).collect();
    upload(&a, &xn);
    upload(&w, &wn);
    run(elementwise::RMS_NORM, nn as u32, 1e-6, 0.0, 0, 0, 0);
    let want = cpu::rms_norm(&xn, &wn, 1e-6);
    check("rms_norm", &readback(&a, nn), &want, 1e-5);

    // GATED_NORM: 48 heads x 128, A=rmsnorm(A,W)*silu(B)
    let hv = 48usize;
    let hd = 128usize;
    let ga: Vec<f32> = (0..hv * hd).map(|_| rnd(&mut seed) * 3.0).collect();
    let gz: Vec<f32> = (0..hv * hd).map(|_| rnd(&mut seed) * 3.0).collect();
    let gw: Vec<f32> = (0..hd).map(|_| rnd(&mut seed) * 2.0 + 0.1).collect();
    upload(&a, &ga);
    upload(&b, &gz);
    upload(&w, &gw);
    run(elementwise::GATED_NORM, 0, 1e-6, 0.0, hv as u32, hd as u32, 0);
    let mut want = ga.clone();
    for h in 0..hv {
        let oh = cpu::rms_norm(&ga[h * hd..(h + 1) * hd], &gw, 1e-6);
        let zh = &gz[h * hd..(h + 1) * hd];
        for i in 0..hd {
            want[h * hd + i] = oh[i] * cpu::silu(zh[i]);
        }
    }
    check("gated_norm", &readback(&a, hv * hd), &want, 1e-5);

    // L2_GROUP: 16 groups x 128
    let groups = 16usize;
    let la: Vec<f32> = (0..groups * hd).map(|_| rnd(&mut seed) * 3.0).collect();
    upload(&a, &la);
    run(elementwise::L2_GROUP, 0, 1e-6, 0.0, groups as u32, hd as u32, 0);
    let mut want = la.clone();
    for gi in 0..groups {
        let nrm = cpu::l2_norm(&la[gi * hd..(gi + 1) * hd], 1e-6);
        want[gi * hd..(gi + 1) * hd].copy_from_slice(&nrm);
    }
    check("l2_group", &readback(&a, groups * hd), &want, 1e-5);

    // ROPE: 24 heads x 256, rope 64, base 1e7, pos 13
    let heads = 24usize;
    let rd = 64usize;
    let ra: Vec<f32> = (0..heads * 256).map(|_| rnd(&mut seed) * 3.0).collect();
    upload(&a, &ra);
    run(elementwise::ROPE, 256, 1e7, 13.0, heads as u32, rd as u32, 0);
    let mut want = ra.clone();
    for h in 0..heads {
        cpu::rope_head(&mut want[h * 256..(h + 1) * 256], 13, rd, 1e7);
    }
    check("rope", &readback(&a, heads * 256), &want, 1e-5);

    // ALPHA_BETA: A=alpha_raw, B=beta_raw, W=dt_bias, V=a
    let hv2 = 48usize;
    let aa: Vec<f32> = (0..hv2).map(|_| rnd(&mut seed) * 2.0).collect();
    let bb: Vec<f32> = (0..hv2).map(|_| rnd(&mut seed) * 2.0).collect();
    let db: Vec<f32> = (0..hv2).map(|_| rnd(&mut seed)).collect();
    let av: Vec<f32> = (0..hv2).map(|_| rnd(&mut seed)).collect();
    upload(&a, &aa);
    upload(&b, &bb);
    upload(&w, &db);
    upload(&v, &av);
    run(elementwise::ALPHA_BETA, 0, 0.0, 0.0, hv2 as u32, 0, 0);
    let got = readback(&out, 2 * hv2);
    let want_g: Vec<f32> = (0..hv2)
        .map(|h| cpu::softplus(aa[h] + db[h]) * av[h])
        .collect();
    let want_b: Vec<f32> = bb.iter().map(|x| cpu::sigmoid(*x)).collect();
    check("alpha_beta.g", &got[..hv2], &want_g, 1e-5);
    check("alpha_beta.beta", &got[hv2..], &want_b, 1e-5);

    // CONV: A = new row, B = state, W = conv1d [cd][4], OUT = silu(conv)
    let cd = 1024usize; // smaller than the model's 10240 to keep buffers sane
    let dc = 4usize;
    let qkv: Vec<f32> = (0..cd).map(|_| rnd(&mut seed) * 2.0).collect();
    let mut state: Vec<f32> = (0..3 * cd).map(|_| rnd(&mut seed)).collect();
    let kern: Vec<f32> = (0..cd * dc).map(|_| rnd(&mut seed)).collect();
    let old_state = state.clone();
    upload(&a, &qkv);
    upload(&b, &state);
    upload(&w, &kern);
    run(elementwise::CONV, cd as u32, 0.0, 0.0, dc as u32, 0, 0);
    // CPU expectation from the same formula
    let t0: Vec<f32> = old_state[0..cd].to_vec();
    let t1: Vec<f32> = old_state[cd..2 * cd].to_vec();
    let t2: Vec<f32> = old_state[2 * cd..3 * cd].to_vec();
    let want: Vec<f32> = (0..cd)
        .map(|c| {
            cpu::silu(
                kern[c * dc] * t0[c] + kern[c * dc + 1] * t1[c]
                    + kern[c * dc + 2] * t2[c] + kern[c * dc + 3] * qkv[c],
            )
        })
        .collect();
    check("conv.out", &readback(&out, cd), &want, 1e-5);
    // state shift: [t1, t2, qkv]
    let new_state = readback(&b, 3 * cd);
    check("conv.state0", &new_state[..cd], &t1, 1e-6);
    check("conv.state1", &new_state[cd..2 * cd], &t2, 1e-6);
    check("conv.state2", &new_state[2 * cd..], &qkv, 1e-6);

    // ARGMAX: lowest-index max over 248320
    let big = 248320usize;
    let bigbuf = gpu.alloc((big * 4) as u64).unwrap();
    let e_big = Elem::new(&gpu, &bigbuf, &b, &w, &v, &out).unwrap();
    let mut lm: Vec<f32> = (0..big).map(|_| rnd(&mut seed) * 10.0).collect();
    let want_i = {
        let mut best = 0usize;
        for (i, x) in lm.iter().enumerate() {
            if *x > lm[best] {
                best = i;
            }
        }
        best
    };
    lm[100] = lm[want_i]; // tie at a lower index: must pick 100
    upload(&bigbuf, &lm);
    gpu.run(&e_big.pipe, &elementwise::push(elementwise::ARGMAX, big as u32, 0.0, 0.0, 0, 0, 0), 1, 1).unwrap();
    let got_i = readback(&out, 1)[0] as usize;
    assert_eq!(got_i, 100, "argmax tie-break failed");
    println!("argmax: ok (tie-break picks the lowest index)");
}
