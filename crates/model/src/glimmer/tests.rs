use super::*;
use half::f16;

pub(super) fn upload<T: bytemuck::Pod>(gpu: &Gpu, data: &[T]) -> Result<Buf> {
    let raw = bytemuck::cast_slice(data);
    let b = gpu.alloc(raw.len() as u64)?;
    gpu.write_buf(&b, raw)?;
    Ok(b)
}

// Hosted macOS VMs expose a virtual Metal device without simdgroup_matrix.
// Only skip that capability mismatch; propagate all other initialization errors.
pub(super) fn hardware_gpu(device: Result<Gpu>) -> Result<Option<Gpu>> {
    match device {
        Err(err)
            if err
                .to_string()
                .contains("Metal device lacks MTLGPUFamilyApple7") =>
        {
            eprintln!("Skipping Glimmer hardware test: {err}");
            Ok(None)
        }
        other => other.map(Some),
    }
}

#[test]
fn streaming_drains_dependent_passes() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new_streaming(128 << 20))? else {
        return Ok(());
    };
    let a = gpu.alloc(4096)?;
    let b = gpu.alloc(4096)?;
    let c = gpu.alloc(4096)?;
    let mut result = [0u32; 1024];
    for value in [0x12345678, 0xabcdef01] {
        let passes = [
            gpu.record_items(&[Item::Fill(&a, 0, 4096, value, false)])?,
            gpu.record_items(&[Item::Copy(&a, 0, &b, 0, 4096)])?,
            gpu.record_items(&[Item::Copy(&b, 0, &c, 0, 4096)])?,
        ];
        gpu.submit_streaming(&passes)?;
        gpu.read_buf(&c, bytemuck::cast_slice_mut(&mut result))?;
        assert!(result.iter().all(|&x| x == value));
    }
    Ok(())
}

#[test]
fn prefix_reuse_respects_ring_eviction() {
    let history: Vec<_> = (0..3000).collect();
    let oldest = history.len() - (WINDOW + CHUNK) as usize;
    let boundary = oldest + WINDOW as usize - 1;
    assert_eq!(reusable(&history, &history, oldest, true), 2999);
    assert_eq!(reusable(&history, &history, oldest, false), 3000);
    assert_eq!(
        reusable(&history, &history[..boundary], oldest, false),
        boundary
    );
    // A second rewind after truncation must still respect the original eviction point.
    assert_eq!(
        reusable(&history[..boundary], &history[..boundary], oldest, true),
        0
    );
    assert_eq!(reusable(&history, &[0, 1, 9], 0, true), 2);
    assert_eq!(reusable(&history, &[0, 1, 9], oldest, true), 0);
    assert_eq!(reusable(&history, &[], 0, true), 0);
}

#[test]
fn mixed_formats_decode_prefill_and_softcap() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    for ty in [
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 30,
    ] {
        check_projection(&gpu, ty)?;
    }
    Ok(())
}

fn check_projection(gpu: &Gpu, ty: u32) -> Result<()> {
    let fmt = quant::Canonical::from_ggml(gguf::GgufType::from_u32(ty).unwrap()).unwrap();
    let size = fmt.block_bytes() as usize;
    let (k, m) = (6656, 64);
    let len = k / fmt.block_elems() as usize * size;
    let mut bytes = vec![0u8; len * m];
    for (index, block) in bytes.chunks_exact_mut(size).enumerate() {
        for (i, b) in block.iter_mut().enumerate() {
            *b = ((i * 191 + index * 17) % 251) as u8;
        }
        if matches!(ty, 0 | 1 | 30) {
            let val = (block[0] as f32 - 125.) * 0.00001;
            match ty {
                0 => block.copy_from_slice(&val.to_le_bytes()),
                1 => block.copy_from_slice(&f16::from_f32(val).to_le_bytes()),
                _ => block.copy_from_slice(&half::bf16::from_f32(val).to_le_bytes()),
            }
        } else if matches!(ty,2|6|8|16..=18|20..=23) {
            let scale = if ty == 23 { 0.000001 } else { 0.00002 };
            block[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
        } else if ty == 10 {
            block[80..82].copy_from_slice(&f16::from_f32(0.0002).to_le_bytes());
            block[82..84].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
        } else if ty == 11 || ty == 14 {
            block[size - 2..].copy_from_slice(&f16::from_f32(0.00002).to_le_bytes());
        } else {
            block[..2].copy_from_slice(&f16::from_f32(0.0002).to_le_bytes());
            block[2..4].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
        }
    }
    let inputs: Vec<_> = (0..k * 37).map(|i| (i as f32 * 0.7).sin()).collect();
    let weights = upload(&gpu, &bytes)?;
    let x = upload(&gpu, &inputs)?;
    let out = gpu.alloc((64 * m * 4) as u64)?;
    for (n, tile, head) in [
        (1, 1, false),
        (3, 1, false),
        (5, 8, false),
        (8, 8, false),
        (13, 16, false),
        (16, 16, false),
        (13, 32, false),
        (37, 64, false),
        (13, 1, true),
    ] {
        // The vocabulary can be even but not divisible by the Q4_K kernel's
        // four rows per SIMD group. Guard the two unused output positions.
        let rows = if head && ty == 12 { m - 2 } else { m };
        if rows < m {
            gpu.write_buf(&out, bytemuck::cast_slice(&vec![f32::NAN; m]))?;
        }
        let frame = upload(&gpu, &[0u32, n, 0, 0])?;
        let p = pipeline(
            &gpu,
            match tile {
                64 => 6,
                8 => 12,
                16 => 10,
                32 => 5,
                _ => 0,
            },
            ty,
            &[&weights, &x, &out, &frame],
        )?;
        let params = [
            k as u32,
            rows as u32,
            head as u32,
            0,
            0,
            0,
            0.2f32.to_bits(),
            20f32.to_bits(),
        ];
        let grid_x = rows.div_ceil(match tile {
            8 => 16,
            16 => 32,
            _ => tile.max(8) as usize,
        }) as u32;
        gpu.run_items(
            &[Item::Dispatch2(
                &p,
                bytemuck::cast_slice(&params),
                grid_x,
                if head { 1 } else { n.div_ceil(tile) },
                true,
            )],
            1,
        )?;
        let mut values = vec![0f32; 37 * m];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut values))?;
        assert!(values[rows..m].iter().all(|v| v.is_nan()));
        let mut row = vec![0f32; k];
        for r in 0..rows {
            quant::dequant_row(fmt, &bytes[r * len..(r + 1) * len], &mut row);
            for t in (if head { n as usize - 1 } else { 0 })..n as usize {
                let dot: f32 = row.iter().zip(&inputs[t * k..]).map(|(a, b)| a * b).sum();
                let expected = if head { 20. * (0.01 * dot).tanh() } else { dot };
                let got = values[if head { r } else { t * m + r }];
                assert!(
                    (expected - got).abs() < 1e-4,
                    "GGML {ty} tile {tile} row {r} token {t}: {got} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

// Time real Glimmer FFN shapes without requiring the 15 GiB Q4_K checkpoint.
// GB/s counts one read of the encoded weights, not measured DRAM traffic.
#[test]
#[ignore = "Metal projection microbenchmark; run on an idle Mac"]
fn q4_k_projection_bench() -> Result<()> {
    let gpu = Gpu::new()?;
    for (k, m) in [(6656u32, 19968u32), (19968, 6656)] {
        let bytes = k / 256 * 144 * m;
        let mut data = vec![0u8; bytes as usize];
        for (i, block) in data.chunks_exact_mut(144).enumerate() {
            block[..4].copy_from_slice(&[0x8e, 0x0a, 0x19, 0x14]);
            for (j, b) in block[4..].iter_mut().enumerate() {
                *b = (i * 17 + j * 191) as u8;
            }
        }
        let w = upload(&gpu, &data)?;
        let x = upload(&gpu, &vec![0.25f32; (k * CHUNK) as usize])?;
        let out = gpu.alloc(u64::from(m * CHUNK * 4))?;
        let frame = gpu.alloc(16)?;
        let make = |op| pipeline(&gpu, op, 12, &[&w, &x, &out, &frame]);
        let step = Step {
            pipe: make(0)?,
            tiled: Some([make(12)?, make(10)?, make(5)?, make(6)?]),
            params: [k, m, 0, 12, 0, 0, 0, 0],
            op: 0,
            barrier: true,
        };
        for n in [1, 8, 16, 32, 64] {
            gpu.write_buf(&frame, bytemuck::cast_slice(&[0u32, n, 0, 0]))?;
            let items: Vec<_> = (0..5).map(|_| step.item(n)).collect();
            let run = || gpu.run_items(&items, 1).map(|s| s / items.len() as f64);
            for _ in 0..5 {
                run()?;
            }
            let mut times = [0.; 9];
            for t in &mut times {
                *t = run()?;
            }
            times.sort_by(f64::total_cmp);
            let s = times[times.len() / 2];
            eprintln!(
                "Q4_K K={k} M={m} N={n}: {:.3} ms, {:.1} GB/s",
                s * 1e3,
                f64::from(bytes) / s * 1e-9
            );
        }
    }
    Ok(())
}

#[test]
fn verifier_argmax_matches_target_with_ties() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let vocab = 202048usize;
    let mut scores = vec![-4f32; vocab * 4];
    scores[5] = 3.;
    scores[vocab - 1] = 3.; // equal winners in distinct SIMD groups
    scores[vocab + 4703] = 1000.;
    scores[vocab + 10000] = 2000.; // equal after softcap
    scores[3 * vocab - 1] = 2.; // last partial SIMD sweep
    let logits = upload(&gpu, &scores)?;
    let output = gpu.alloc(4 * 4)?;
    let frame = upload(&gpu, &[0u32, 4, 0, 0])?;
    let p = pipeline(&gpu, 11, 0, &[&logits, &output, &frame])?;
    let params = [vocab as u32, 0, 0, 0, 0, 0, 1f32.to_bits(), 20f32.to_bits()];
    gpu.run_items(&[Item::Dispatch(&p, bytemuck::cast_slice(&params), 4)], 1)?;
    let mut actual = [0u32; 4];
    gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut actual))?;
    assert_eq!(actual, [5, 4703, vocab as u32 - 1, 0]);
    Ok(())
}

#[test]
fn assistant_bf16_and_dynamic_convolution() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let frame = upload(&gpu, &[0u32, 3, 0, 0])?;
    let weights = upload(&gpu, &vec![0x3f80u16; 256 * 64])?;
    let input = upload(&gpu, &vec![0.5f32; 256 * 8])?;
    let output = gpu.alloc(64 * 16 * 4)?;
    let pipe = pipeline(&gpu, 12, 30, &[&weights, &input, &output, &frame])?;
    let params = [256u32, 64, 0, 30, 0, 0, 0, 0];
    gpu.run_items(
        &[Item::Dispatch(&pipe, bytemuck::cast_slice(&params), 4)],
        1,
    )?;
    let mut values = vec![0f32; 64 * 3];
    gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut values))?;
    assert!(values.iter().all(|&v| v == 128.));
    let data = upload(
        &gpu,
        &(1..=3).flat_map(|i| [i as f32; 64]).collect::<Vec<_>>(),
    )?;
    let base = upload(&gpu, &[1f32; 64 * 4])?;
    let coeff = upload(&gpu, &(0..48).map(|i| (i % 16) as f32).collect::<Vec<_>>())?;
    let pipe = pipeline(&gpu, 8, 0, &[&data, &coeff, &base, &output, &frame])?;
    for side in 0..=1u32 {
        let params = [64u32, side, 0, 0, 0, 0, 0, 0];
        gpu.run_items(
            &[Item::Dispatch(&pipe, bytemuck::cast_slice(&params), 1)],
            1,
        )?;
        gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut values))?;
        for (i, &v) in values.iter().enumerate() {
            let t = (i / 64) as f32;
            let calc = |s: u32| {
                let w = (1 + s * 8 + (i % 64 / 16) as u32) as f32;
                (t + 1.) * w + t * (w + 4.)
            };
        assert_eq!(v, calc(0) + if side == 1 { calc(1) } else { 0. });
        }
    }
    Ok(())
}

#[test]
fn mpp_tiled_gemm_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    // Verify OP 12 (BN=8), OP 10 (BN=16), OP 5 (BN=32), OP 6 (BN=64) against CPU
    // with partial N tails and a NaN-filled guard band past n * m.
    let fmt = quant::Canonical::from_ggml(gguf::GgufType::from_u32(12).unwrap()).unwrap();
    let size = fmt.block_bytes() as usize;
    let (k, m) = (512usize, 128usize);
    let len = k / fmt.block_elems() as usize * size;
    let mut bytes = vec![0u8; len * m];
    for (index, block) in bytes.chunks_exact_mut(size).enumerate() {
        block[..2].copy_from_slice(&f16::from_f32(0.0002).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
        for (i, b) in block[4..].iter_mut().enumerate() {
            *b = ((i * 191 + index * 17) % 251) as u8;
        }
    }
    let max_n = 73usize;
    let inputs: Vec<f32> = (0..k * (max_n + 16)).map(|i| (i as f32 * 0.7).sin()).collect();
    let w = upload(&gpu, &bytes)?;
    let x = upload(&gpu, &inputs)?;
    let out = gpu.alloc(((max_n + 4) * m * 4) as u64)?;
    for (op, bm, bn, n) in [
        (12u32, 16u32, 8u32, 5usize),
        (12, 16, 8, 8),
        (10, 32, 16, 13),
        (10, 32, 16, 16),
        (5, 32, 32, 25),
        (5, 32, 32, 32),
        (6, 64, 64, 37),
        (6, 64, 64, max_n),
    ] {
        gpu.write_buf(
            &out,
            bytemuck::cast_slice(&vec![f32::NAN; (max_n + 4) * m]),
        )?;
        let frame = upload(&gpu, &[0u32, n as u32, 0, 0])?;
        let p = pipeline(&gpu, op, 12, &[&w, &x, &out, &frame])?;
        let params = [k as u32, m as u32, 0, 12, 0, 0, 0, 0];
        gpu.run_items(
            &[Item::Dispatch2(
                &p,
                bytemuck::cast_slice(&params),
                (m as u32).div_ceil(bm),
                (n as u32).div_ceil(bn),
                true,
            )],
            1,
        )?;
        let mut values = vec![0f32; (max_n + 4) * m];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut values))?;
        assert!(
            values[n * m..].iter().all(|v| v.is_nan()),
            "op {op} n={n} wrote past n*m guard band"
        );
        let mut row = vec![0f32; k];
        for r in 0..m {
            quant::dequant_row(fmt, &bytes[r * len..(r + 1) * len], &mut row);
            for t in 0..n {
                let expected: f32 = row.iter().zip(&inputs[t * k..]).map(|(a, b)| a * b).sum();
                let got = values[t * m + r];
                assert!(
                    (expected - got).abs() < 1e-4,
                    "MPP op {op} n={n} row {r} tok {t}: {got} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn causal_gqa_wrap_and_gate() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    // Two queries straddling ring wrap; future and evicted slots must not leak.
    let (heads, kv, ring, window) = (32usize, 2usize, 10usize, 8usize);
    let mut cache = vec![0u16; ring * kv * 256];
    for pos in 1..=10 {
        for h in 0..kv {
            let off = ((pos % ring) * kv + h) * 256;
            cache[off] = f16::from_f32(pos as f32).to_bits();
            cache[off + 128..off + 256].fill(f16::from_f32((pos + h * 16) as f32).to_bits());
        }
    }
    let n = heads * 128 * 2;
    let q = upload(&gpu, &vec![1f32; n])?;
    let gate = upload(&gpu, &vec![0f32; n])?;
    let buf = upload(&gpu, &cache)?;
    let frame = upload(&gpu, &[9u32, 2, 0, 0])?;
    let out = gpu.alloc((n * 4) as u64)?;
    let p = pipeline(&gpu, 3, 0, &[&q, &buf, &gate, &out, &frame])?;
    let params = [
        heads as u32,
        kv as u32,
        ring as u32,
        window as u32,
        0,
        0,
        0,
        0,
    ];
    gpu.run_items(
        &[Item::Dispatch2(
            &p,
            bytemuck::cast_slice(&params),
            heads as u32,
            2,
            true,
        )],
        1,
    )?;
    let mut values = vec![0f32; n];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut values))?;
    for (i, row) in values.chunks_exact(128).enumerate() {
        let end = 9 + i / heads;
        let mut sum = 0.;
        let mut accum = 0.;
        for pos in end + 1 - window..=end {
            let a = (pos as f32 / 128f32.sqrt()).exp();
            sum += a;
            accum += a * (pos + (i % heads) / 16 * 16) as f32;
        }
        let expected = 0.5 * accum / sum;
        assert!(
            row.iter().all(|v| (v - expected).abs() < 1e-4),
            "head {i}: {} vs {expected}",
            row[0]
        );
    }
    Ok(())
}

#[test]
fn causal_gqa_q8_wrap_and_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (heads, kv, ring, window, n) = (32usize, 2usize, 10usize, 8usize, 12usize);
    let mut k_in = vec![0f32; n * kv * 128];
    let mut v_in = vec![0f32; n * kv * 128];
    let mut q_in = vec![0f32; n * heads * 128];
    let mut gate_in = vec![0f32; n * heads * 128];
    for t in 0..n {
        for h in 0..kv {
            for d in 0..128 {
                k_in[(t * kv + h) * 128 + d] = ((t * 17 + h * 31 + d) as f32 * 0.13).sin() * 2.5;
                v_in[(t * kv + h) * 128 + d] = ((t * 23 + h * 11 + d) as f32 * 0.19).cos() * 1.8;
            }
        }
        for h in 0..heads {
            for d in 0..128 {
                q_in[(t * heads + h) * 128 + d] = ((t * 7 + h * 5 + d) as f32 * 0.11).sin();
                gate_in[(t * heads + h) * 128 + d] = ((d as f32) * 0.05).cos();
            }
        }
    }
    let ones_w = upload(&gpu, &vec![1f32; 128])?;
    let inv_freq = upload(
        &gpu,
        &(0..32)
            .flat_map(|i| [10000f32.powf(-(2 * i) as f32 / 64.), 10000f32.powf(-(2 * i + 1) as f32 / 64.)])
            .collect::<Vec<_>>(),
    )?;
    let gate = upload(&gpu, &gate_in)?;
    let params = [heads as u32, kv as u32, ring as u32, window as u32, 1e-6f32.to_bits(), 0, 0, 0];
    let mut outputs = Vec::new();
    for kv_q8 in [false, true] {
        let frame = gpu.alloc(16)?;
        let q = gpu.alloc((2 * heads * 128 * 4) as u64)?;
        let k = gpu.alloc((2 * kv * 128 * 4) as u64)?;
        let v = gpu.alloc((2 * kv * 128 * 4) as u64)?;
        let cache = gpu.alloc((ring * kv * if kv_q8 { 68 } else { 128 } * 4) as u64)?;
        let out = gpu.alloc((2 * heads * 128 * 4) as u64)?;
        let p2 = pipeline_with_kv(&gpu, 2, 0, &[&q, &k, &v, &ones_w, &ones_w, &cache, &inv_freq, &frame], kv_q8)?;
        let p3 = pipeline_with_kv(&gpu, 3, 0, &[&q, &cache, &gate, &out, &frame], kv_q8)?;
        let mut all_res = Vec::with_capacity(n * heads * 128);
        // Step in pairs (<= swa_free = ring - window = 2) so pos 10..12 wraps cleanly onto 0..2.
        for pos in (0..n).step_by(2) {
            gpu.write_buf(&frame, bytemuck::cast_slice(&[pos as u32, 2u32, 0, 0]))?;
            gpu.write_buf(&q, bytemuck::cast_slice(&q_in[pos * heads * 128..(pos + 2) * heads * 128]))?;
            gpu.write_buf(&k, bytemuck::cast_slice(&k_in[pos * kv * 128..(pos + 2) * kv * 128]))?;
            gpu.write_buf(&v, bytemuck::cast_slice(&v_in[pos * kv * 128..(pos + 2) * kv * 128]))?;
            gpu.run_items(
                &[
                    Item::Dispatch2(&p2, bytemuck::cast_slice(&params), (heads + kv) as u32, 2, true),
                    Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, 2, true),
                ],
                1,
            )?;
            let mut chunk_res = vec![0f32; 2 * heads * 128];
            gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut chunk_res))?;
            all_res.extend_from_slice(&chunk_res);
        }
        outputs.push(all_res);
    }
    let max_diff = outputs[0]
        .iter()
        .zip(&outputs[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(max_diff < 2e-2, "Q8_0 KV vs FP16 KV wrap max diff {max_diff}");
    Ok(())
}

/// GLIMMER_REFERENCE, if supplied, is a raw f32 logits vector for token IDs 1..=33.
#[test]
#[ignore = "set GLIMMER_GGUF to a Muse Glimmer 1.5 checkpoint or synthetic fixture"]
fn full_graph() -> Result<()> {
    let path = std::env::var("GLIMMER_GGUF")?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let gpu = Gpu::new()?;
    let mut model = Glimmer::new(&g, &gpu, 128)?;
    let ids: Vec<_> = (1..=33).collect();
    let (cold, hit) = model.eval_logits(&gpu, &ids)?;
    assert_eq!(hit, 0);
    assert!(cold.iter().all(|x| x.is_finite()) && cold.iter().any(|x| x.abs() > 1e-5));
    let tol = if model.is_kv_q8() { 5e-2 } else { 1e-3 };
    let check = |reference: &[f32], label: &str| {
        assert_eq!(cold.len(), reference.len());
        assert!(reference.iter().all(|x| x.is_finite()));
        let err = cold
            .iter()
            .zip(reference)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{label}: max logit delta {err}, argmax {} vs {}",
            sample::argmax(&cold),
            sample::argmax(reference)
        );
        assert!(err < tol);
    };
    if let Ok(file) = std::env::var("GLIMMER_REFERENCE") {
        let data = std::fs::read(file)?;
        check(bytemuck::cast_slice(&data), "reference");
    }
    model.prime_prefix(&gpu, &ids[..32])?;
    let (step, hit) = model.eval_logits(&gpu, &ids)?;
    assert_eq!(hit, 32);
    check(&step, "recorded decode");
    model.prime_prefix(&gpu, &ids[..30])?;
    let (tail, hit) = model.eval_logits(&gpu, &ids)?;
    assert_eq!(hit, 30);
    check(&tail, "short tail");
    let mut branch = ids.clone();
    branch[27] = 37;
    let (warm, hit) = model.eval_logits(&gpu, &branch)?;
    assert_eq!(hit, 27);
    model.reset();
    let (fresh, hit) = model.eval_logits(&gpu, &branch)?;
    assert_eq!(hit, 0);
    assert!(warm.iter().zip(fresh).all(|(w, f)| (w - f).abs() < tol));
    Ok(())
}

/// Verifies all 5 invariants from AGENTS.md §5 on real Glimmer (FP16 and Q8_0 KV).
#[test]
#[ignore = "set GLIMMER_GGUF to verify eval_logits_batch 5 invariants on hardware"]
fn glimmer_eval_logits_batch_five_invariants() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let mg = Gguf::open(std::path::Path::new(&model_path))?;
    let gpu = Gpu::new()?;
    let mut model = Glimmer::new(&mg, &gpu, 2500)?;
    // 1. Edge cases: empty suffixes, empty suffix Err, ctx overflow Err, empty prefix, Q=1
    assert!(model.eval_logits_batch(&gpu, &[1, 2, 3], &[])?.0.is_empty());
    assert!(model.eval_logits_batch(&gpu, &[1, 2, 3], &[&[]]).is_err());
    let overflow: Vec<u32> = vec![1; 2501];
    assert!(model.eval_logits_batch(&gpu, &[1, 2], &[&overflow]).is_err());
    let (empty_pfx, _) = model.eval_logits_batch(&gpu, &[], &[&[1u32, 2, 3], &[4, 5]])?;
    let (seq0, _) = model.eval_logits(&gpu, &[1, 2, 3])?;
    assert_eq!(empty_pfx[0], seq0);

    // 2. SWA wrap (prefix len 2060 > WINDOW 2048) + short (<8) & medium (>=8) segments
    let prefix: Vec<u32> = (0..2060).map(|i| 1 + (i % 200) as u32).collect();
    let s1: Vec<u32> = vec![10, 20, 30];
    let s2: Vec<u32> = vec![11, 21, 31, 41, 51, 61, 71, 81, 91];
    let s3: Vec<u32> = vec![12, 22];
    let s4: Vec<u32> = vec![13, 23, 33, 43, 53];
    let mut expected = Vec::new();
    for suf in [&s1, &s2, &s3, &s4] {
        let mut full = prefix.clone();
        full.extend_from_slice(suf);
        expected.push(model.eval_logits(&gpu, &full)?.0);
    }
    // Single-question path
    let (q1, _) = model.eval_logits_batch(&gpu, &prefix, &[&s1])?;
    assert_eq!(q1[0], expected[0]);
    // Multi-question forward order + tolerance (< 1e-3 FP16, < 5e-2 Q8_0)
    let tol = if model.is_kv_q8() { 5e-2 } else { 1e-3 };
    let (bat, hit) = model.eval_logits_batch(&gpu, &prefix, &[&s1, &s2, &s3, &s4])?;
    assert!(hit >= prefix.len());
    for (qi, (got, exp)) in bat.iter().zip(&expected).enumerate() {
        assert!(got.iter().all(|x| x.is_finite()), "nonfinite logit in batch q={qi}");
        let err = got.iter().zip(exp).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < tol, "SWA wrap batch q={qi} max diff {err} >= {tol}");
        assert_eq!(sample::argmax(got), sample::argmax(exp));
    }
    // 3. Order invariance (reverse order == 0.000000 diff!) & multi-sub-batch consistency
    let (rev, _) = model.eval_logits_batch(&gpu, &prefix, &[&s4, &s3, &s2, &s1])?;
    for qi in 0..4 {
        assert!(rev[3 - qi].iter().all(|x| x.is_finite()));
        let delta = bat[qi].iter().zip(&rev[3 - qi]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert_eq!(delta, 0.0, "order invariance broken for q={qi}: delta={delta}");
    }
    // 3b. Multi-sub-batch kernel-boundary ([120, 120, 10, 10] vs reversed), >MAX_SEGS (34 segs) & mixed oversized suffix
    let k_pfx: Vec<u32> = (0..32).map(|i| 1 + (i % 50) as u32).collect();
    let suf_a: Vec<u32> = (0..120).map(|i| 10 + (i % 90) as u32).collect();
    let suf_b: Vec<u32> = (0..120).map(|i| 30 + (i % 90) as u32).collect();
    let suf_c: Vec<u32> = (0..10).map(|i| 90 + i as u32).collect();
    let suf_d: Vec<u32> = (0..10).map(|i| 100 + i as u32).collect();
    let suf_over: Vec<u32> = (0..260).map(|i| 1 + (i % 100) as u32).collect();
    let mut k_exp = Vec::new();
    for suf in [&suf_a, &suf_b, &suf_c, &suf_d, &suf_over] {
        let mut full = k_pfx.clone();
        full.extend_from_slice(suf);
        k_exp.push(model.eval_logits(&gpu, &full)?.0);
    }
    let (k_fwd, _) = model.eval_logits_batch(&gpu, &k_pfx, &[&suf_a, &suf_b, &suf_c, &suf_d, &suf_over])?;
    let (k_rev, _) = model.eval_logits_batch(&gpu, &k_pfx, &[&suf_over, &suf_d, &suf_c, &suf_b, &suf_a])?;
    for qi in 0..5 {
        assert!(k_fwd[qi].iter().all(|x| x.is_finite()) && k_rev[4 - qi].iter().all(|x| x.is_finite()));
        let seq_diff = k_fwd[qi].iter().zip(&k_exp[qi]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(seq_diff < tol, "kernel-boundary sequential diff q={qi}: {seq_diff}");
        let rev_diff = k_fwd[qi].iter().zip(&k_rev[4 - qi]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(rev_diff < if qi == 4 { 1e-5 } else { 1e-6 }, "kernel-boundary order diff q={qi}: {rev_diff}");
        if qi < 4 {
            assert_eq!(rev_diff, 0.0, "batched kernel-boundary order diff q={qi}: {rev_diff}");
        }
    }
    // > MAX_SEGS (34 segments across multiple sub-batches)
    let many: Vec<Vec<u32>> = (0..34).map(|i| vec![10 + (i as u32), 20 + (i as u32)]).collect();
    let many_refs: Vec<&[u32]> = many.iter().map(|v| v.as_slice()).collect();
    let (many_fwd, many_hit) = model.eval_logits_batch(&gpu, &k_pfx, &many_refs)?;
    assert_eq!(many_hit, 34 * k_pfx.len());
    let many_rev_refs: Vec<&[u32]> = many_refs.iter().copied().rev().collect();
    let (many_rev, _) = model.eval_logits_batch(&gpu, &k_pfx, &many_rev_refs)?;
    for qi in 0..34 {
        assert_eq!(many_fwd[qi], many_rev[33 - qi], "34-seg permutation mismatch at {qi}");
    }
    // 4. Prefix immutability: duplicate suffix across many segments / sub-batches matches < 1e-5
    let (rep, _) = model.eval_logits_batch(&gpu, &prefix, &[&s1, &s2, &s1, &s2])?;
    let dup_delta = rep[0].iter().zip(&rep[2]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(dup_delta < 1e-5, "prefix state mutated across segments: {dup_delta}");
    // 5. Interleaved follow-up eval_logits + generate sharing prefix cleanly
    let mut follow_ids = prefix.clone();
    follow_ids.extend_from_slice(&s1);
    let (follow_logits, fhit) = model.eval_logits(&gpu, &follow_ids)?;
    assert_eq!(fhit, prefix.len());
    let f_delta = follow_logits.iter().zip(&expected[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(f_delta < tol, "follow-up eval_logits corrupted: {f_delta}");
    let mut gen_bat = Vec::new();
    model.generate(&gpu, &follow_ids, 8, None, &mut |id| {
        gen_bat.push(id);
        true
    })?;
    model.reset();
    let mut gen_cold = Vec::new();
    model.generate(&gpu, &follow_ids, 8, None, &mut |id| {
        gen_cold.push(id);
        true
    })?;
    assert_eq!(gen_bat, gen_cold, "follow-up generate diverged from cold baseline");
    // 6. SWA ring wrap rewind: batch write past swa_ring must advance oldest so shorter prefix recomputes cleanly.
    let prefix2: Vec<u32> = (0..2300).map(|i| 1 + (i % 200) as u32).collect();
    let wrap_sufs: [&[u32]; 4] = [&[10, 20, 30, 40], &[11, 21, 31, 41], &[12, 22, 32, 42], &[13, 23, 33, 43]];
    let _ = model.eval_logits_batch(&gpu, &prefix2, &wrap_sufs)?;
    let (rewound, rhit) = model.eval_logits(&gpu, &prefix2[..64])?;
    assert_eq!(rhit, 0, "overwritten SWA slots must invalidate shorter prefix rewind");
    model.reset();
    let (fresh_short, _) = model.eval_logits(&gpu, &prefix2[..64])?;
    let rewind_delta = rewound.iter().zip(&fresh_short).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(rewind_delta < 1e-5, "shorter prefix rewind mismatch after SWA wrap: {rewind_delta}");
    Ok(())
}

/// Requires both GLIMMER_GGUF and GLIMMER_DRAFT environment variables.
#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_DRAFT to verify end-to-end DFlash-2 parity"]
fn dflash_propose_and_verify_parity() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let draft_path = std::env::var("GLIMMER_DRAFT")?;
    let mg = Gguf::open(std::path::Path::new(&model_path))?;
    let tok_id = |s: &str| -> u32 {
        mg.vocab
            .tokens
            .iter()
            .position(|t| t == s)
            .or_else(|| mg.vocab.tokens.iter().position(|t| t.trim_start_matches('Ġ') == s))
            .expect(s) as u32
    };
    let prompt: Vec<u32> = ["Count", "from", "1", "to", "100", ":", "1", ",", "2", ",", "3", ",", "4", ","]
        .into_iter()
        .map(tok_id)
        .collect();
    let (gpu_plain, mut plain) = Glimmer::open(&mg, 512, None, 0)?;
    let (gpu_draft, mut drafted) =
        Glimmer::open(&mg, 512, Some(std::path::Path::new(&draft_path)), usize::MAX)?;
    let mut seq_out = Vec::new();
    plain.generate(&gpu_plain, &prompt, 64, None, &mut |id| {
        seq_out.push(id);
        true
    })?;
    let mut dflash_out = Vec::new();
    drafted.generate(&gpu_draft, &prompt, 64, None, &mut |id| {
        dflash_out.push(id);
        true
    })?;
    assert_eq!(dflash_out, seq_out, "DFlash-2 greedy must match plain token-for-token");
    let (rounds, accepted, proposed) = drafted.draft_stats().expect("draft stats");
    assert!(rounds > 0 && proposed > 0 && accepted * 2 >= proposed, "low DFlash counting yield: {accepted}/{proposed} in {rounds} rounds");
    // Also exercise T > 0 sampled DFlash-2 end-to-end with non-zero accepted proposals.
    let scfg = sample::SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.0 };
    drafted.reset();
    let mut sampled_out = Vec::new();
    drafted.generate(&gpu_draft, &prompt, 48, Some((&scfg, 12345u64)), &mut |id| {
        sampled_out.push(id);
        true
    })?;
    assert_eq!(sampled_out.len(), 48);
    let (_, acc2, prop2) = drafted.draft_stats().expect("sampled draft stats");
    assert!(prop2 > proposed && acc2 > accepted, "T=0.6 DFlash-2 made zero sampled progress");
    Ok(())
}

#[test]
#[ignore = "physical 30B FFN shape bandwidth probe"]
fn ffn_bandwidth() -> Result<()> {
    let gpu = Gpu::new()?;
    let (k, m) = (6656u32, 19968u32);
    for ty in [17, 10, 13, 11, 12, 14, 8] {
        let fmt = gguf::GgufType::from_u32(ty).unwrap();
        let stride = fmt.block_bytes() as usize;
        let elems = fmt.block_elems() as usize;
        let bytes = (k as usize / elems * m as usize) * stride;
        let mut data = vec![0x51u8; bytes];
        for b in data.chunks_exact_mut(stride) {
            if ty == 8 {
                b[..2].copy_from_slice(&f16::from_f32(0.00002).to_le_bytes());
                continue;
            }
            b[..4].copy_from_slice(&[0xe8, 0x26, 0xb1, 0x20]);
            b[4..8].fill(1);
            b[8..12].fill(85);
            b[stride - 2..].copy_from_slice(&f16::from_f32(0.00002).to_le_bytes());
            if ty == 10 {
                b[80..82].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
            }
        }
        // Exercise the full codebook rather than repeatedly fetching one entry.
        if ty == 17 {
            for (i, b) in data.chunks_exact_mut(stride).enumerate() {
                for (j, code) in b[2..66].chunks_exact_mut(2).enumerate() {
                    code.copy_from_slice(&((i * 32 + j) as u16).wrapping_mul(40503).to_le_bytes());
                }
            }
        }
        let w = upload(&gpu, &data)?;
        let x = upload(&gpu, &vec![0.001f32; k as usize * 64])?;
        let y = gpu.alloc(m as u64 * 64 * 4)?;
        for (tile, op) in [(1, 0), (8, 12), (16, 10), (32, 5), (64, 6)] {
            let f = upload(&gpu, &[0u32, tile])?;
            let p = pipeline(&gpu, op, ty, &[&w, &x, &y, &f])?;
            let params = [k, m, 0, 0, 0, 0, 0, 0];
            let items = [Item::Dispatch(
                &p,
                bytemuck::cast_slice(&params),
                m / match tile {
                    8 => 16,
                    16 => 32,
                    _ => tile.max(8),
                },
            )];
            gpu.run_items(&items, 5)?;
            let secs = gpu.run_items(&items, 60)?;
            eprintln!(
                "{fmt:?} {tile} tokens: {:.1} us, {:.2} GB/s of weights",
                secs * 1e6,
                bytes as f64 / secs / 1e9
            );
        }
    }
    Ok(())
}
