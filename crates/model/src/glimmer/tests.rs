use super::*;
use half::f16;

fn upload<T: bytemuck::Pod>(gpu: &Gpu, data: &[T]) -> Result<Buf> {
    let raw = bytemuck::cast_slice(data);
    let b = gpu.alloc(raw.len() as u64)?;
    gpu.write_buf(&b, raw)?;
    Ok(b)
}

// Hosted macOS VMs expose a virtual Metal device without simdgroup_matrix.
// Only skip that capability mismatch; propagate all other initialization errors.
fn hardware_gpu(device: Result<Gpu>) -> Result<Option<Gpu>> {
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
        (13, 32, false),
        (37, 64, false),
        (13, 1, true),
    ] {
        let frame = upload(&gpu, &[0u32, n])?;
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
            m as u32,
            head as u32,
            0,
            0,
            0,
            0.2f32.to_bits(),
            20f32.to_bits(),
        ];
        gpu.run_items(
            &[Item::Dispatch2(
                &p,
                bytemuck::cast_slice(&params),
                m.div_ceil(match tile {
                    8 => 16,
                    16 => 32,
                    _ => tile.max(8) as usize,
                }) as u32,
                if head { 1 } else { n.div_ceil(tile) },
                true,
            )],
            1,
        )?;
        let mut values = vec![0f32; 37 * m];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut values))?;
        let mut row = vec![0f32; k];
        for r in 0..m {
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
    let frame = upload(&gpu, &[0u32, 4])?;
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
    let frame = upload(&gpu, &[0u32, 3])?;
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
    let frame = upload(&gpu, &[9u32, 2])?;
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
    let check = |reference: &[f32], label: &str| {
        assert_eq!(cold.len(), reference.len());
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
        assert!(reference.iter().all(|x| x.is_finite()) && err < 1e-3);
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
    assert!(warm.iter().zip(fresh).all(|(w, f)| (w - f).abs() < 1e-3));
    Ok(())
}

#[test]
#[ignore = "physical 30B FFN shape bandwidth probe"]
fn ffn_bandwidth() -> Result<()> {
    let gpu = Gpu::new()?;
    let (k, m) = (6656u32, 19968u32);
    for ty in [17, 10, 13, 11, 12, 14] {
        let fmt = gguf::GgufType::from_u32(ty).unwrap();
        let stride = fmt.block_bytes() as usize;
        let bytes = (k / 256 * m) as usize * stride;
        let mut data = vec![0x51u8; bytes];
        for b in data.chunks_exact_mut(stride) {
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
