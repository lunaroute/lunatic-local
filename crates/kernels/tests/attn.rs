//! attn.comp parity: KV append + causal GQA softmax attention vs the CPU
//! oracle's core math. Run with -- --ignored --nocapture.
use kernels::{attn_pipe, AttnPush};
use vk::Gpu;

fn rnd(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32) / 16777216.0 - 0.5
}

#[test]
#[ignore = "needs the GPU"]
fn append_and_attend_match_the_cpu_reference() {
    let gpu = Gpu::new().unwrap();
    let hd = 256usize;
    let nq = 24usize;
    let kvn = 4usize;
    let ctx = 128usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let rep = nq / kvn;

    // A serves both ops: APPEND reads [newK | newV] (2*kvn*hd), ATTEND reads q
    // (nq*hd) — size it for the larger.
    let a = gpu.alloc((nq * hd * 4) as u64).unwrap();
    let vb = gpu.alloc((kvn * hd * 4) as u64).unwrap();
    // f16 KV: two halves per u32
    let kbuf = gpu.alloc((ctx * kvn * hd * 2) as u64).unwrap();
    let vbuf = gpu.alloc((ctx * kvn * hd * 2) as u64).unwrap();
    let out = gpu.alloc((nq * hd * 4) as u64).unwrap();
    let scores = gpu.alloc((nq * ctx * 4) as u64).unwrap();
    let pipe = attn_pipe(&gpu, &a, &vb, &kbuf, &vbuf, &out, &scores).unwrap();

    let mut seed = 0xABCDEFu32;
    let mut cpu_k: Vec<Vec<f32>> = Vec::new();
    let mut cpu_v: Vec<Vec<f32>> = Vec::new();

    for pos in 0..12u32 {
        // ---- append ----
        let nk: Vec<f32> = (0..kvn * hd).map(|_| rnd(&mut seed)).collect();
        let nv: Vec<f32> = (0..kvn * hd).map(|_| rnd(&mut seed)).collect();
        gpu.write_buf(&a, bytemuck::cast_slice(&nk)).unwrap();
        gpu.write_buf(&vb, bytemuck::cast_slice(&nv)).unwrap();
        let push = bytemuck::bytes_of(&AttnPush {
            op: 0, pos, ctx: ctx as u32, n_heads: nq as u32,
            n_kv: kvn as u32, hd: hd as u32, scale, meta: 0,
        }).to_vec();
        gpu.run(&pipe, &push, (2 * kvn * hd / 256) as u32, 1).unwrap();
        // the cache stores f16: mirror the rounding in the oracle
        let f16rt = |x: f32| half::f16::from_f32(x).to_f32();
        cpu_k.push(nk.iter().map(|&x| f16rt(x)).collect());
        cpu_v.push(nv.iter().map(|&x| f16rt(x)).collect());

        // ---- attend ----
        let q: Vec<f32> = (0..nq * hd).map(|_| rnd(&mut seed)).collect();
        gpu.write_buf(&a, bytemuck::cast_slice(&q)).unwrap();
        let push = bytemuck::bytes_of(&AttnPush {
            op: 1, pos, ctx: ctx as u32, n_heads: nq as u32,
            n_kv: kvn as u32, hd: hd as u32, scale, meta: 0,
        }).to_vec();
        gpu.run(&pipe, &push, nq as u32, 1).unwrap();

        // CPU oracle: per q-head, softmax over [0..=pos], weighted V
        let mut want = vec![0f32; nq * hd];
        for h in 0..nq {
            let kvh = h / rep;
            let mut s = vec![0f32; (pos + 1) as usize];
            for (t, sc) in s.iter_mut().enumerate() {
                let mut acc = 0.0;
                for i in 0..hd {
                    acc += q[h * hd + i] * cpu_k[t][kvh * hd + i];
                }
                *sc = acc * scale;
            }
            let mx = s.iter().fold(-f32::INFINITY, |m, v| m.max(*v));
            let sum: f32 = s.iter().map(|v| (v - mx).exp()).sum();
            for i in 0..hd {
                let mut acc = 0.0;
                for (t, sc) in s.iter().enumerate() {
                    acc += (sc - mx).exp() * cpu_v[t][kvh * hd + i];
                }
                want[h * hd + i] = acc / sum;
            }
        }

        let mut got = vec![0f32; nq * hd];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got)).unwrap();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| ((g - w) / (w.abs() + 1.0)).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "pos {pos}: worst rel {worst}");
        println!("pos {pos}: ok (worst rel {worst:.2e})");
    }

    // KV cache content check: unpack the f16 pairs and compare
    let mut kraw = vec![0u32; ctx * kvn * hd / 2];
    gpu.read_buf(&kbuf, bytemuck::cast_slice_mut(&mut kraw)).unwrap();
    for (t, k) in cpu_k.iter().enumerate() {
        for i in 0..kvn * hd / 2 {
            let word = kraw[t * (kvn * hd / 2) + i];
            let a = half::f16::from_bits(word as u16).to_f32();
            let b = half::f16::from_bits((word >> 16) as u16).to_f32();
            assert_eq!(a, k[2 * i], "K[{t}][{}]", 2 * i);
            assert_eq!(b, k[2 * i + 1], "K[{t}][{}]", 2 * i + 1);
        }
    }
    println!("kv cache (f16): {} positions intact", cpu_k.len());
}
