//! One-hot probe for gemv_kq: x = e_w means out[0] must equal the
//! dequantized weight y[w] exactly (act quant reconstructs 1.0 in the
//! hot group, 0 elsewhere). Run: --ignored --nocapture
use quant::Canonical;
use std::path::Path;
const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

fn row0_oracle(e: &sidecar::Entry, sc: &sidecar::Sidecar, k: usize) -> Vec<f32> {
    let c = e.canonical;
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    let codes = sc.codes(e);
    let params = sc.params(e);
    let cpb: usize = quant::segments(c)
        .iter()
        .filter(|(s, _, _)| *s == quant::STREAM_CODES)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let ppb: usize = quant::segments(c)
        .iter()
        .filter(|(s, _, _)| *s == quant::STREAM_PARAMS)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let mut v = vec![0f32; k];
    let mut block = vec![0u8; bb];
    let mut deq = vec![0f32; be];
    for b in 0..k / be {
        let (mut co, mut po) = (0usize, 0usize);
        for (stream, start, len) in quant::segments(c) {
            let len = *len as usize;
            let start = *start as usize;
            let stream = *stream;
            let (src, base) = if stream == quant::STREAM_CODES {
                (codes, b * cpb + co)
            } else {
                (params, b * ppb + po)
            };
            block[start..start + len].copy_from_slice(&src[base..base + len]);
            if stream == quant::STREAM_CODES {
                co += len
            } else {
                po += len
            }
        }
        quant::dequant_block(c, &block, &mut deq);
        v[b * be..b * be + be].copy_from_slice(&deq);
    }
    v
}

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_onehot_probe() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let _ = g;
    for name in ["blk.23.attn_v.weight", "blk.1.attn_gate.weight"] {
        let Some(e0) = sc.tensor(name) else { continue };
        let e = e0.clone();
        let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
        let y = row0_oracle(&e, &sc, k);
        println!("{name}: k={k} rows={} canon={:?}", e.rows, e.canonical);
        println!("  oracle y[0..6] = {:?}", &y[0..6]);
        if e.canonical != Canonical::Q4K && e.canonical != Canonical::Q6K {
            continue;
        }
        let mut got = vec![0f32; 64.min(k)];
        for w in 0..got.len() {
            let mut x = vec![0f32; k];
            x[w] = 1.0;
            got[w] = kernels::gemv(&gpu, &sc, name, &x).unwrap()[0];
        }
        // where does each got value come from in the oracle?
        for w in 0..got.len() {
            let src = (0..k).find(|&i| (y[i] - got[w]).abs() < 1e-4);
            println!("  w={} got {:+.5}  want {:+.5}  src={}", w, got[w], y[w], src.map(|v| v.to_string()).unwrap_or_else(|| "-".into()));
        }
    }
}

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_batch_matches_sequential() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let _ = g;
    for name in [
        "blk.1.attn_gate.weight", "output.weight", "blk.1.ffn_up.weight",
        "blk.23.attn_v.weight", "blk.0.attn_gate.weight", "blk.1.attn_qkv.weight",
        "blk.2.ssm_out.weight", "blk.0.ffn_down.weight", "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight", "blk.0.attn_qkv.weight",
    ] {
        let Some(e) = sc.tensor(name) else { continue };
        let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
        if !matches!(
            e.canonical,
            quant::Canonical::Q4K | quant::Canonical::Q5K | quant::Canonical::Q6K
                | quant::Canonical::Q3K | quant::Canonical::Iq4Xs
                | quant::Canonical::Iq3Xxs | quant::Canonical::Iq3S
        ) {
            continue;
        }
        let mut seed = 7u32;
        let mut mk = || -> Vec<f32> {
            (0..k)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32) / 16777216.0 * 4.0 - 2.0
                })
                .collect()
        };
        for m in [2usize, 4] {
            let xs: Vec<Vec<f32>> = (0..m).map(|_| mk()).collect();
            let batch = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
            // reference: the SAME dp4a code path at M=1 (kernels::gemv routes
            // some formats to the generic f32 kernel — not comparable)
            let mut worst = 0f32;
            for (mi, x) in xs.iter().enumerate() {
                let one = kernels::gemv_m(&gpu, &sc, name, &[x.clone()]).unwrap()[0].clone();
                for (a, b) in batch[mi].iter().zip(&one) {
                    worst = worst.max((a - b).abs());
                }
            }
            println!("{name} m={m}: worst diff vs M=1 dp4a runs {worst:.2e}");
            assert!(worst < 1e-5, "{name} m={m} diverges ({worst:.2e})");
        }
    }
}

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_batch_bandwidth() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let _ = g;
    // warm the GPU first
    let name = "blk.0.attn_gate.weight";
    let e = sc.tensor(name).unwrap().clone();
    let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
    let x: Vec<f32> = vec![0.01; k];
    for _ in 0..4 {
        let _ = kernels::gemv(&gpu, &sc, name, &x).unwrap();
    }
    let iters = 30;
    for (label, name) in [("IQ4_XS  6144x5120", "blk.0.attn_gate.weight"), ("Q5_K  248320x5120", "output.weight")] {
        let e = sc.tensor(name).unwrap().clone();
        let bytes = e.codes_len + e.params_len;
        for m in [1usize, 2, 4] {
            let xs: Vec<Vec<f32>> = (0..m).map(|_| x.clone()).collect();
            // warm
            let _ = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
            }
            let per = t.elapsed().as_secs_f64() / iters as f64;
            println!(
                "{label} m={m}: {:.3} ms = {:.1} GB/s",
                per * 1e3,
                bytes as f64 / per / 1e9
            );
        }
    }
}

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_batch_ffndown_detail() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let _ = g;
    let name = "blk.0.ffn_down.weight";
    let e = sc.tensor(name).unwrap().clone();
    let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
    let mut seed = 5u32;
    let mut mk = || -> Vec<f32> {
        (0..k).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 16777216.0 * 4.0 - 2.0
        }).collect()
    };
    let xs: Vec<Vec<f32>> = (0..2).map(|_| mk()).collect();
    let batch = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
    let ones: Vec<Vec<f32>> = xs.iter().map(|x| kernels::gemv(&gpu, &sc, name, x).unwrap()).collect();
    let mut bad_rows = 0usize;
    let mut worst = (0usize, 0f32);
    for mi in 0..2 {
        for (r, (a, b)) in batch[mi].iter().zip(&ones[mi]).enumerate() {
            let d = (a - b).abs();
            if d > 1e-5 {
                bad_rows += 1;
                if d > worst.1 { worst = (r, d); }
            }
        }
    }
    println!(
        "{name} k={k} rows={}: {bad_rows} bad rows, worst row {} diff {:.3e}",
        e.rows,
        worst.0,
        worst.1
    );
    // per-32-group scan of the worst row: find which act groups matter
    let r = worst.0;
    println!("m0[row]={:?} m1[row]={:?}", batch[0][r], ones[0][r]);
}

/// two IDENTICAL M=4 pipe creations in one process must agree —
/// catches non-deterministic compilation (register allocation flakiness).
#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_batch_m4_deterministic() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc")).unwrap();
    for name in ["blk.0.attn_qkv.weight", "blk.1.ffn_up.weight"] {
        let mut seed = 7u32;
        let mut mk = |k: usize| -> Vec<f32> {
            (0..k)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32) / 16777216.0 * 4.0 - 2.0
                })
                .collect()
        };
        let e = sc.tensor(name).unwrap();
        let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
        let xs: Vec<Vec<f32>> = (0..4).map(|_| mk(k)).collect();
        let a = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
        let b = kernels::gemv_m(&gpu, &sc, name, &xs).unwrap();
        let worst = a.iter().zip(&b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        println!("{name}: twin M=4 runs worst {worst:.2e}");
        assert!(worst < 1e-5, "{name}: M=4 nondeterministic ({worst:.2e})");
    }
}
