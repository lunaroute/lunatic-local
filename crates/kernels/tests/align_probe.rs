//! Decisive probe for params-stream alignment: two blocks per row with
//! deliberately distinct scales. If the kernel reads block 1's scale from
//! block 0's bytes, these cannot match.
use std::path::Path;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn make_gguf(path: &Path, tensors: &[(&str, u32, u64, u64, Vec<u8>)]) {
    // (name, type id, rows, k, raw bytes)
    const ALIGN: u64 = 32;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for (_, _, _, _, data) in tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    for ((name, ty, rows, k, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&k.to_le_bytes());
        buf.extend_from_slice(&rows.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf).unwrap();
}

fn fp16(f: f32) -> [u8; 2] {
    half::f16::from_f32(f).to_bits().to_le_bytes()
}

#[test]
#[ignore = "requires the GPU"]
fn distinct_block_scales_survive_the_kernel() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("probe.gguf");

    // Q3_K from the ggml fixture: 4 blocks, one row, k=512 — plus variants
    // with qs / hmask / scales zeroed to bisect any divergence
    let fx = std::fs::read("../../crates/quant/tests/fixtures/q3_K.bin").unwrap();
    let q3k_raw = fx[10..10 + 4 * 110].to_vec();
    // IQ-grid formats from their ggml fixtures (2 blocks, k=512) to catch
    // divergences on real ggml-generated data
    let iq2xxs = std::fs::read("../../crates/quant/tests/fixtures/iq2_xxs.bin").unwrap();
    let iq2xxs_raw = iq2xxs[10..10 + 2 * 66].to_vec();
    let iq2xs = std::fs::read("../../crates/quant/tests/fixtures/iq2_xs.bin").unwrap();
    let iq2xs_raw = iq2xs[10..10 + 2 * 74].to_vec();
    let iq2s = std::fs::read("../../crates/quant/tests/fixtures/iq2_s.bin").unwrap();
    let iq2s_raw = iq2s[10..10 + 2 * 86].to_vec();
    let iq3xxs = std::fs::read("../../crates/quant/tests/fixtures/iq3_xxs.bin").unwrap();
    let iq3xxs_raw = iq3xxs[10..10 + 2 * 98].to_vec();
    let iq3s = std::fs::read("../../crates/quant/tests/fixtures/iq3_s.bin").unwrap();
    let iq3s_raw = iq3s[10..10 + 2 * 110].to_vec();

    let v_qs0 = std::fs::read("/tmp/v_qs0.bin").unwrap()[..220].to_vec();
    let v_hm0 = std::fs::read("/tmp/v_hm0.bin").unwrap()[..220].to_vec();
    let v_sc0 = std::fs::read("/tmp/v_sc0.bin").unwrap()[..220].to_vec();

    // IQ3_XXS rows from the REAL model tensor (k=17408, 68 blocks/row):
    // 1-row and 2-row probes split data-vs-shape
    let rg = gguf::Gguf::open(std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf")).unwrap();
    let rt = rg.tensor_bytes("blk.0.ffn_down.weight").unwrap().to_vec();
    assert_eq!(rt.len(), 5120 * 68 * 98);
    let iq3xxs_real1 = rt[..68 * 98].to_vec();
    let iq3xxs_real2 = rt[..2 * 68 * 98].to_vec();
    let tiled = std::fs::read("/tmp/iq3_tiled.bin").unwrap()[..6664].to_vec();
    let last17 = std::fs::read("/tmp/iq3_last17.bin").unwrap()[..1666].to_vec();
    let last16 = std::fs::read("/tmp/iq3_last16.bin").unwrap()[..1568].to_vec();

    // Q8_0 variants to isolate the trigger:
    //   a) 2 rows x k=64   (blocks_per_row=2, 1 workgroup)
    //   b) 48 rows x k=64  (blocks_per_row=2, 6 workgroups)
    //   c) 2 rows x k=5120 (blocks_per_row=160, 1 workgroup)
    let mk_q8 = |rows: u64, k: u64| -> Vec<u8> {
        let mut v = Vec::new();
        for _row in 0..rows {
            for _blk in 0..(k / 32) {
                v.extend_from_slice(&fp16(1.0));
                v.extend_from_slice(&[100u8; 32]);
            }
        }
        v
    };
    let q8 = mk_q8(2, 64);
    // one block per row: isolates the per-block term
    let mk_q8_scaled = |rows: u64, blocks: u64, d: f32, qs: u8| -> Vec<u8> {
        let mut v = Vec::new();
        for _row in 0..rows {
            for _blk in 0..blocks {
                v.extend_from_slice(&fp16(d));
                v.extend_from_slice(&[qs; 32]);
            }
        }
        v
    };
    // block0 = 100s, block1 = 0s: per-block attribution
    let mut mix = Vec::new();
    for _row in 0..2 {
        mix.extend_from_slice(&fp16(1.0));
        mix.extend_from_slice(&[100u8; 32]);
        mix.extend_from_slice(&fp16(1.0));
        mix.extend_from_slice(&[0u8; 32]);
    }
    // IQ4_NL: 2 rows x k=64 (2 blocks/row), scales 1.0 and -2.0, codes 0x01
    let mut nl = Vec::new();
    for _row in 0..2 {
        nl.extend_from_slice(&fp16(1.0));
        nl.extend_from_slice(&[0x11u8; 16]);
        nl.extend_from_slice(&fp16(-2.0));
        nl.extend_from_slice(&[0x11u8; 16]);
    }
    make_gguf(
        &path,
        &[
            ("probe.q8", 8, 2, 64, q8.clone()),
            ("probe.q3k", 11, 1, 512, q3k_raw),
            ("probe.iq2xxs", 16, 1, 512, iq2xxs_raw),
            ("probe.iq2xs", 17, 1, 512, iq2xs_raw),
            ("probe.iq2s", 22, 1, 512, iq2s_raw),
            ("probe.iq3xxs", 18, 1, 512, iq3xxs_raw),
            ("probe.iq3s", 21, 1, 512, iq3s_raw),
            ("probe.iq3r1", 18, 1, 17408, iq3xxs_real1),
            ("probe.iq3r2", 18, 2, 17408, iq3xxs_real2),
            ("probe.iq3t", 18, 1, 17408, tiled.clone()),
            ("probe.iq3t4", 18, 1, 1024, tiled[..392].to_vec()),
            ("probe.iq3t8", 18, 1, 2048, tiled[..784].to_vec()),
            ("probe.iq3t16", 18, 1, 4096, tiled[..1568].to_vec()),
            ("probe.iq3t17", 18, 1, 4352, tiled[..1666].to_vec()),
            ("probe.iq3last17", 18, 1, 4352, last17),
            ("probe.iq3last16", 18, 1, 4096, last16),
            ("probe.iq3t18", 18, 1, 4608, tiled[..1764].to_vec()),
            ("probe.iq3t19", 18, 1, 4864, tiled[..1862].to_vec()),
            ("probe.iq3t20", 18, 1, 5120, tiled[..1960].to_vec()),
            ("probe.iq3t32", 18, 1, 8192, tiled[..3136].to_vec()),
            ("probe.iq3t33", 18, 1, 8448, tiled[..3234].to_vec()),
            ("probe.iq3t64", 18, 1, 16384, tiled[..6272].to_vec()),
            ("probe.q3qs0", 11, 1, 512, v_qs0),
            ("probe.q3hm0", 11, 1, 512, v_hm0),
            ("probe.q3sc0", 11, 1, 512, v_sc0),
            ("probe.b1", 8, 2, 32, mk_q8_scaled(2, 1, 1.0, 100)),
            ("probe.d2", 8, 2, 32, mk_q8_scaled(2, 1, 2.0, 100)),
            ("probe.q50", 8, 2, 32, mk_q8_scaled(2, 1, 1.0, 50)),
            ("probe.mix", 8, 2, 64, mix),
            ("probe.q8b", 8, 48, 64, mk_q8(48, 64)),
            ("probe.q8c", 8, 2, 5120, mk_q8(2, 5120)),
            ("probe.nl", 20, 2, 64, nl),
        ],
    );
    let g = gguf::Gguf::open(&path).unwrap();
    let sc_path = tmp.path().join("probe.qsc");
    sidecar::build(&g, &sc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    println!("sidecar tensors: {:?}", sc.tensors().iter().map(|e| e.name.clone()).collect::<Vec<_>>());

    let gpu = vk::Gpu::new().unwrap();
    for (name, canon, k) in [
        ("probe.q8", quant::Canonical::Q8, 64usize),
        ("probe.q3k", quant::Canonical::Q3K, 512),
        ("probe.iq2xxs", quant::Canonical::Iq2Xxs, 512),
        ("probe.iq2xs", quant::Canonical::Iq2Xs, 512),
        ("probe.iq2s", quant::Canonical::Iq2S, 512),
        ("probe.iq3xxs", quant::Canonical::Iq3Xxs, 512),
        ("probe.iq3s", quant::Canonical::Iq3S, 512),
        ("probe.iq3r1", quant::Canonical::Iq3Xxs, 17408),
        ("probe.iq3r2", quant::Canonical::Iq3Xxs, 17408),
        ("probe.iq3t", quant::Canonical::Iq3Xxs, 17408),
        ("probe.iq3t4", quant::Canonical::Iq3Xxs, 1024),
        ("probe.iq3t8", quant::Canonical::Iq3Xxs, 2048),
        ("probe.iq3t16", quant::Canonical::Iq3Xxs, 4096),
        ("probe.iq3t17", quant::Canonical::Iq3Xxs, 4352),
        ("probe.iq3last17", quant::Canonical::Iq3Xxs, 4352),
        ("probe.iq3last16", quant::Canonical::Iq3Xxs, 4096),
        ("probe.iq3t18", quant::Canonical::Iq3Xxs, 4608),
        ("probe.iq3t19", quant::Canonical::Iq3Xxs, 4864),
        ("probe.iq3t20", quant::Canonical::Iq3Xxs, 5120),
        ("probe.iq3t32", quant::Canonical::Iq3Xxs, 8192),
        ("probe.iq3t33", quant::Canonical::Iq3Xxs, 8448),
        ("probe.iq3t64", quant::Canonical::Iq3Xxs, 16384),
        ("probe.q3qs0", quant::Canonical::Q3K, 512),
        ("probe.q3hm0", quant::Canonical::Q3K, 512),
        ("probe.q3sc0", quant::Canonical::Q3K, 512),
        ("probe.b1", quant::Canonical::Q8, 32),
        ("probe.d2", quant::Canonical::Q8, 32),
        ("probe.q50", quant::Canonical::Q8, 32),
        ("probe.mix", quant::Canonical::Q8, 64),
        ("probe.q8b", quant::Canonical::Q8, 64),
        ("probe.q8c", quant::Canonical::Q8, 5120),
        ("probe.nl", quant::Canonical::Iq4Nl, 64),
    ] {
        // x must be non-uniform: with x=ones a weight-order permutation inside
        // a group sums identically and order bugs go undetected
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.731).sin() * 0.9).collect();
        let e = sc.tensor(name).unwrap().clone();
        let plan = kernels::Resident::plan(&sc, name).unwrap();
        println!(
            "{name}: entry rows={} n_blocks={} codes_len={} params_len={} | plan rows={} k={} bytes={}",
            e.rows, e.n_blocks, e.codes_len, e.params_len, plan.rows, plan.weights_per_row, plan.bytes
        );
        println!(
            "  plan: use_l4t={} fmt={} cb={} pb={} we={} blocks/row={}",
            plan.use_l4t, plan.fmt, plan.cb, plan.pb, plan.we,
            plan.weights_per_row / plan.we
        );
        println!("  codes[0..16]  = {:?}", &sc.codes(&e)[..16]);
        let pn = sc.params(&e).len().min(8); println!("  params[0..{}]  = {:?}", pn, &sc.params(&e)[..pn]);
        let got = kernels::gemv(&gpu, &sc, name, &x).unwrap();
        let got2 = kernels::gemv(&gpu, &sc, name, &x).unwrap();   // same input twice
        let mut x3 = x.clone(); for v in x3.iter_mut() { *v *= 2.0; }
        let got3 = kernels::gemv(&gpu, &sc, name, &x3).unwrap();  // x doubled
        let want = quant::gemv_ref_f32(canon, sc.codes(&e), sc.params(&e), e.rows, k as u64, &x);
        println!(
            "{name}: got {:?} | again {:?} | x2 {:?} | want {:?}",
            &got[..2.min(got.len())], &got2[..2.min(got2.len())], &got3[..2.min(got3.len())],
            &want[..2.min(want.len())]
        );
        let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("{name}: max abs err {max:e}  (rows={} k={} blocks/row={})", e.rows, k, e.n_blocks as u64 / e.rows);

        // same format, real-model shape, same process: does the difference
        // follow the data or the shape?
        let real = std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
        if real.exists() {
            let g2 = gguf::Gguf::open(real).unwrap();
            let sc2p = real.with_extension("qsc");
            if !sc2p.exists() { sidecar::build(&g2, &sc2p, 4096).unwrap(); }
            let sc2 = sidecar::Sidecar::open(&sc2p).unwrap();
            let name2 = "blk.0.ssm_alpha.weight";
            let e2 = sc2.tensor(name2).unwrap().clone();
            let k2 = (e2.n_blocks * e2.canonical.block_elems() / e2.rows) as usize;
            let x2: Vec<f32> = (0..k2).map(|i| ((i as f32) * 0.013).sin() * 2.0 - 0.1).collect();
            let got2 = kernels::gemv(&gpu, &sc2, name2, &x2).unwrap();
            let want2 = quant::gemv_ref_f32(quant::Canonical::Q8, sc2.codes(&e2), sc2.params(&e2), e2.rows, k2 as u64, &x2);
            let max = got2.iter().zip(&want2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("real Q8 shape rows={} k={}: max abs err {max:e}", e2.rows, k2);
        }

    }
}
