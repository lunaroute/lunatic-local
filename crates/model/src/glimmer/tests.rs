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
        let op = match tile {
            64 => 6,
            8 => 12,
            16 => 10,
            32 => 5,
            _ => 0,
        };
        let p = pipeline(&gpu, op, ty, &[&weights, &x, &out, &frame])?;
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
            attn_fast: None,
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

#[test]
fn attn_fast_gqa4_split_and_tiled_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (heads, kv, ring, window, prefix_len, max_n) = (32usize, 2usize, 80usize, 32usize, 90usize, 40usize);
    let groups = (heads / 4) as u32;
    let total_toks = prefix_len + max_n;
    let mut k_in = vec![0f32; total_toks * kv * 128];
    let mut v_in = vec![0f32; total_toks * kv * 128];
    let mut q_in = vec![0f32; max_n * heads * 128];
    let mut gate_in = vec![0f32; max_n * heads * 128];
    for t in 0..total_toks {
        for h in 0..kv {
            for d in 0..128 {
                k_in[(t * kv + h) * 128 + d] = ((t * 17 + h * 31 + d) as f32 * 0.13).sin() * 2.0;
                v_in[(t * kv + h) * 128 + d] = ((t * 23 + h * 11 + d) as f32 * 0.19).cos() * 1.5;
            }
        }
    }
    for t in 0..max_n {
        for h in 0..heads {
            for d in 0..128 {
                q_in[(t * heads + h) * 128 + d] = ((t * 7 + h * 5 + d) as f32 * 0.11).sin();
                gate_in[(t * heads + h) * 128 + d] = ((t * 3 + h + d) as f32 * 0.05).cos();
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
    let mut frame_data = vec![0u32; FRAME_WORDS as usize];
    for kv_q8 in [false, true] {
        let frame = gpu.alloc(FRAME_WORDS as u64 * 4)?;
        let q = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let k = gpu.alloc((max_n * kv * 128 * 4) as u64)?;
        let v = gpu.alloc((max_n * kv * 128 * 4) as u64)?;
        let cache = gpu.alloc((ring * kv * if kv_q8 { 68 } else { 128 } * 4) as u64)?;
        let out_ref = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let out_fast = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let p_out = gpu.alloc((8 * heads * 128 * 4) as u64)?;
        let p_stats = gpu.alloc((8 * heads * 8) as u64)?;
        let p2 = pipeline_with_kv(&gpu, 2, 0, &[&q, &k, &v, &ones_w, &ones_w, &cache, &inv_freq, &frame], kv_q8)?;
        let p3 = pipeline_with_kv(&gpu, 3, 0, &[&q, &cache, &gate, &out_ref, &frame], kv_q8)?;
        let p15 = pipeline_with_kv(&gpu, 15, 0, &[&q, &cache, &p_out, &p_stats, &frame], kv_q8)?;
        let p16 = pipeline_with_kv(&gpu, 16, 0, &[&p_out, &p_stats, &gate, &out_fast, &frame], false)?;
        let p17 = pipeline_with_kv(&gpu, 17, 0, &[&q, &cache, &gate, &out_fast, &frame], kv_q8)?;
        let p18 = pipeline_with_kv(&gpu, 18, 0, &[&q, &cache, &gate, &out_fast, &frame], kv_q8)?;

        // Write prefix 0..90 so cache wraps past ring=80.
        let mut pos = 0usize;
        while pos < prefix_len {
            let chunk = (prefix_len - pos).min(max_n);
            frame_data.fill(0);
            frame_data[0] = pos as u32;
            frame_data[1] = chunk as u32;
            gpu.write_buf(&frame, bytemuck::cast_slice(&frame_data))?;
            gpu.write_buf(&q, bytemuck::cast_slice(&q_in[..chunk * heads * 128]))?;
            gpu.write_buf(&k, bytemuck::cast_slice(&k_in[pos * kv * 128..(pos + chunk) * kv * 128]))?;
            gpu.write_buf(&v, bytemuck::cast_slice(&v_in[pos * kv * 128..(pos + chunk) * kv * 128]))?;
            gpu.run_items(
                &[Item::Dispatch2(&p2, bytemuck::cast_slice(&params), (heads + kv) as u32, chunk as u32, true)],
                1,
            )?;
            pos += chunk;
        }

        let mut check_case = |label: &str, n: usize, seg: bool, fast_items: Vec<Item<'_>>| -> Result<()> {
            frame_data.fill(0);
            frame_data[0] = prefix_len as u32;
            frame_data[1] = n as u32;
            if seg {
                frame_data[2] = 1;
                frame_data[3] = 2;
                for i in 0..n {
                    let s0 = if i < 4 { 0 } else { 4 };
                    frame_data[8 + i] = (prefix_len + (i % 4)) as u32;
                    frame_data[8 + MAX_CHUNK as usize + i] = s0;
                }
            }
            gpu.write_buf(&frame, bytemuck::cast_slice(&frame_data))?;
            gpu.write_buf(&q, bytemuck::cast_slice(&q_in[..n * heads * 128]))?;
            gpu.write_buf(&k, bytemuck::cast_slice(&k_in[prefix_len * kv * 128..(prefix_len + n) * kv * 128]))?;
            gpu.write_buf(&v, bytemuck::cast_slice(&v_in[prefix_len * kv * 128..(prefix_len + n) * kv * 128]))?;
            let mut items = vec![
                Item::Dispatch2(&p2, bytemuck::cast_slice(&params), (heads + kv) as u32, n as u32, true),
                Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true),
            ];
            items.extend(fast_items);
            gpu.run_items(&items, 1)?;
            let mut ref_buf = vec![0f32; n * heads * 128];
            let mut fast_buf = vec![0f32; n * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut ref_buf))?;
            gpu.read_buf(&out_fast, bytemuck::cast_slice_mut(&mut fast_buf))?;
            let max_diff = ref_buf
                .iter()
                .zip(&fast_buf)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "{label} (kv_q8={kv_q8}) max diff {max_diff} >= 1e-4"
            );
            Ok(())
        };

        check_case(
            "OP15+16_decode",
            1,
            false,
            vec![
                Item::Dispatch2(&p15, bytemuck::cast_slice(&params), groups, 8, true),
                Item::Dispatch2(&p16, bytemuck::cast_slice(&params), heads as u32, 1, true),
            ],
        )?;
        check_case(
            "OP17_verify_n8",
            8,
            false,
            vec![Item::Dispatch2(&p17, bytemuck::cast_slice(&params), groups, 8, true)],
        )?;
        check_case(
            "OP17_segmented_n8",
            8,
            true,
            vec![Item::Dispatch2(&p17, bytemuck::cast_slice(&params), groups, 8, true)],
        )?;
        check_case(
            "OP18_tiled_n40",
            40,
            false,
            vec![Item::Dispatch2(&p18, bytemuck::cast_slice(&params), groups, 40u32.div_ceil(2), true)],
        )?;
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
    let wf_err = warm
        .iter()
        .zip(&fresh)
        .map(|(w, f)| (w - f).abs())
        .fold(0f32, f32::max);
    eprintln!("warm vs fresh: max logit delta {wf_err} (tol {tol})");
    assert!(wf_err < tol);
    Ok(())
}

#[test]
#[ignore = "set GLIMMER_GGUF to verify GPU OP 11 greedy argmax matches CPU argmax bit-for-bit"]
fn greedy_gpu_argmax_matches_cpu() -> Result<()> {
    let path = std::env::var("GLIMMER_GGUF")?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let gpu = Gpu::new()?;
    let mut model = Glimmer::new(&g, &gpu, 320)?;
    assert!(model.decode_greedy.is_some(), "expected resident decode_greedy");
    // Check both short (< 256 -> OP 3 + OP 11) and long (>= 256 -> OP 15+16 + OP 11) paths.
    for (label, prompt_len, n_gen) in [("short", 16usize, 16usize), ("long", 260usize, 8usize)] {
        let prompt: Vec<u32> = (0..prompt_len).map(|i| 1 + (i % 100) as u32).collect();
        model.reset();
        let mut gpu_toks = Vec::new();
        model.generate(&gpu, &prompt, n_gen, None, &mut |id| {
            gpu_toks.push(id);
            true
        })?;
        assert_eq!(gpu_toks.len(), n_gen);
        model.reset();
        let mut cur = prompt;
        let mut cpu_toks = Vec::new();
        for _ in 0..n_gen {
            let (logits, _) = model.eval_logits(&gpu, &cur)?;
            let tok = sample::argmax(&logits);
            cpu_toks.push(tok);
            cur.push(tok);
        }
        assert_eq!(
            gpu_toks, cpu_toks,
            "GPU OP 11 greedy ({label}) diverged from CPU argmax"
        );
    }
    Ok(())
}

#[test]
fn decision_batches_preserve_standalone_reductions() {
    let tokens = [1u32; 65];
    let suffixes = [2, 9, 3, 1, 8, 2, 16, 17, 32, 33, 48, 49, 64, 65].map(|n| &tokens[..n]);
    let (batches, sequential) = decision_batches(64, &suffixes, 64, 64);
    assert_eq!(sequential, [9, 10, 13]);
    assert_eq!(batches, [
        (Projection::Decode, vec![0, 3, 5]),
        (Projection::Tiled(0), vec![2, 4]),
        (Projection::Tiled(1), vec![1, 6]),
        (Projection::Tiled(2), vec![7, 8]),
        (Projection::Tiled(3), vec![11]),
        (Projection::Tiled(3), vec![12]),
    ]);
    let (many, _) = decision_batches(64, &[&tokens[..1]; 34], 64, 64);
    assert_eq!(many[0].1.len(), MAX_SEGS as usize);
    assert_eq!(many[1], (Projection::Decode, vec![32, 33]));
}

#[test]
fn cached_prefill_matches_cold_spans() {
    for chunk in [64, 128, 256] {
        for end in 1..=chunk * 2 + 48 {
            let mut pos = 0;
            while pos < end {
                let left = end - pos;
                let width = if (33..=48).contains(&left) { 32 } else { left.min(chunk) };
                for skipped in 0..width {
                    assert_eq!(
                        prefill_span(pos + skipped, end, chunk),
                        (width - skipped, Projection::for_rows(width as u32)),
                    );
                }
                pos += width;
            }
        }
    }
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
    // Packing additional short suffixes must not change their individual reductions.
    let (short, _) = model.eval_logits_batch(&gpu, &prefix, &[&[44], &s3, &[55, 66], &s2])?;
    assert!(short[1] == expected[2], "packed two-token suffix diverged from decode");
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
    let mut seq_out = Vec::new();
    plain.generate(&gpu_plain, &prompt, 64, None, &mut |id| {
        seq_out.push(id);
        true
    })?;
    let scfg = sample::SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.01 };
    let mut sampled_ref = Vec::new();
    plain.reset();
    plain.generate(&gpu_plain, &prompt, 48, Some((&scfg, 12345)), &mut |id| {
        sampled_ref.push(id);
        true
    })?;
    // Compare full distributions across the 256-token split-KV threshold,
    // not just the near-certain counting tokens.
    let long_prompt: Vec<_> = prompt.iter().copied().cycle().take(252).collect();
    let mut reference_rows = Vec::new();
    if plain.is_kv_q8() {
        plain.reset();
        plain.prefill(&gpu_plain, &long_prompt, true, None)?;
        for id in &seq_out[..11] {
            plain.run_token(&gpu_plain, *id, true)?;
            reference_rows.push(plain.logits.clone());
        }
    }
    drop((plain, gpu_plain));
    let (gpu_draft, mut drafted) =
        Glimmer::open(&mg, 512, Some(std::path::Path::new(&draft_path)), usize::MAX)?;
    let mut dflash_out = Vec::new();
    drafted.generate(&gpu_draft, &prompt, 64, None, &mut |id| {
        dflash_out.push(id);
        true
    })?;
    assert_eq!(dflash_out, seq_out, "DFlash-2 greedy must match plain token-for-token");
    let (rounds, accepted, proposed) = drafted.draft_stats().expect("draft stats");
    assert!(rounds > 0 && proposed > 0 && accepted * 2 >= proposed, "low DFlash counting yield: {accepted}/{proposed} in {rounds} rounds");
    // Also exercise T > 0 sampled DFlash-2 end-to-end with non-zero accepted proposals.
    drafted.reset();
    let mut sampled_out = Vec::new();
    drafted.generate(&gpu_draft, &prompt, 48, Some((&scfg, 12345u64)), &mut |id| {
        sampled_out.push(id);
        true
    })?;
    assert_eq!(sampled_out, sampled_ref, "seeded sampling diverged from plain decode");
    let (_, acc2, prop2) = drafted.draft_stats().expect("sampled draft stats");
    assert!(prop2 > proposed && acc2 > accepted, "T=0.6 DFlash-2 made zero sampled progress");
    if drafted.is_kv_q8() {
        drafted.reset();
        drafted.prefill(&gpu_draft, &long_prompt, true, None)?;
        // Recorded width and a dynamically dispatched tail, including their KV handoff.
        for range in [0..8, 8..11] {
            drafted.run_inner(&gpu_draft, &seq_out[range.clone()], true, VerifyMode::sampled(true))?;
            let vocab = drafted.logits.len();
            let mut rows = vec![0f32; range.len() * vocab];
            gpu_draft.read_buf(&drafted.buffers[2], bytemuck::cast_slice_mut(&mut rows))?;
            for (i, row) in range.zip(rows.chunks_exact(vocab)) {
                assert!(row == reference_rows[i], "Q8 sampled verification changed logits at row {i}");
            }
        }
    }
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

/// Exact 52-layer per-op timing breakdown at N=1, 8, 16, 256 plus DFlash-2 propose breakdown.
#[test]
#[ignore = "set GLIMMER_GGUF (and optional GLIMMER_DRAFT) to profile Glimmer op breakdown"]
fn glimmer_profile_breakdown() -> Result<()> {
    use std::time::Instant;
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let draft_path = std::env::var("GLIMMER_DRAFT").ok();
    let mg = Gguf::open(std::path::Path::new(&model_path))?;
    let (gpu, mut model) = Glimmer::open(
        &mg,
        2560,
        draft_path.as_deref().map(std::path::Path::new),
        usize::MAX,
    )?;
    let steps_per_layer = (model.steps.len() - 2) / 52;
    assert_eq!(steps_per_layer, 13, "expected 13 steps/layer, got {steps_per_layer}");
    let names = [
        "0_attn_q",
        "1_attn_k",
        "2_attn_v",
        "3_attn_gate",
        "4_op2_rope_kv",
        "5_op3_attn",
        "6_attn_out",
        "7_op14_post_attn",
        "8_ffn_gate",
        "9_ffn_up",
        "10_op4_silu",
        "11_ffn_down",
        "12_op14_post_ffn",
    ];
    fn median5(mut f: impl FnMut() -> Result<f64>) -> Result<f64> {
        for _ in 0..2 {
            let _ = f()?;
        }
        let mut ts = [0f64; 5];
        for t in &mut ts {
            *t = f()?;
        }
        ts.sort_by(f64::total_cmp);
        Ok(ts[2])
    }
    let head_idx = model.steps.len() - 1;
    // Warm up KV up to pos=1900 so long-context attention reads real cached pages.
    let warmup_ids: Vec<u32> = (0..1900).map(|i| 1 + (i % 500) as u32).collect();
    model.prime_prefix(&gpu, &warmup_ids)?;

    for (label, n, pos) in [
        ("N=1_pos128", 1u32, 128u32),
        ("N=1_pos1900", 1, 1900),
        ("N=8_pos1900", 8, 1900),
        ("N=16_pos1900", 16, 1900),
        ("N=256_pos1792", 256, 1792),
    ] {
        eprintln!("\n=== {label} (52 layers) ===");
        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[pos, n, 0, 0]))?;
        let mut total = 0f64;
        // Initial norm
        let rec0 = gpu.record_items(&[model.steps[0].item(n)])?;
        let t0 = median5(|| {
            let s = Instant::now();
            gpu.submit_recorded(&rec0)?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        })?;
        total += t0;
        eprintln!("  {:<20}: {:7.3} ms", "pre_attn_norm", t0);

        for (si, name) in names.iter().enumerate() {
            let mut items = Vec::with_capacity(104);
            for l in 0..52 {
                model.steps[1 + l * 13 + si].push_items(n, None, false, pos >= 256, &mut items);
            }
            let rec = gpu.record_items(&items)?;
            let ms = median5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rec)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;
            total += ms;
            eprintln!("  {:<20}: {:7.3} ms ({:5.1}%)", name, ms, 0.0);
        }

        // Output head (only when N=1 for 1-row buffer, or verify_head when draft loaded)
        let mut head_ms = 0f64;
        if n == 1 {
            let rech = gpu.record_items(&[model.steps[head_idx].item(1)])?;
            head_ms = median5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rech)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;
            total += head_ms;
            eprintln!("  {:<20}: {:7.3} ms", "output_head_202k", head_ms);
        }

        // Full recorded end-to-end GPU pass
        let full_ms = if n == 1 {
            let cmd = if pos >= 256 {
                model.decode_long.as_ref().unwrap_or(&model.decode[0])
            } else {
                &model.decode[0]
            };
            median5(|| {
                let s = Instant::now();
                gpu.submit_recorded(cmd)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?
        } else if n == 8 || n == 16 {
            if let Some(cmds) = &model.verify_cmds {
                median5(|| {
                    let s = Instant::now();
                    gpu.submit_recorded(&cmds[usize::from(n == 16)])?;
                    Ok(s.elapsed().as_secs_f64() * 1e3)
                })?
            } else {
                0.0
            }
        } else if n == 256 && model.prefill_chunk.is_some() {
            median5(|| {
                let s = Instant::now();
                gpu.submit_recorded(model.prefill_chunk.as_ref().unwrap())?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?
        } else {
            0.0
        };
        eprintln!(
            "  SUM_52L={total:.3} ms  FULL_RECORDED={full_ms:.3} ms  (head={head_ms:.3} ms)"
        );
    }

    // Host-side phase breakdown for N=1 greedy decode
    eprintln!("\n=== N=1 Host & Sync Phases ===");
    let emb_ms = median5(|| {
        let s = Instant::now();
        let v = model.embed_tokens(&[42])?;
        std::hint::black_box(v);
        Ok(s.elapsed().as_secs_f64() * 1e3)
    })?;
    let inputs = model.embed_tokens(&[42])?;
    let wr_ms = median5(|| {
        let s = Instant::now();
        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[128u32, 1, 0, 0]))?;
        gpu.write_buf(&model.buffers[1], bytemuck::cast_slice(&inputs))?;
        Ok(s.elapsed().as_secs_f64() * 1e3)
    })?;
    let gpu_ms = median5(|| {
        let s = Instant::now();
        gpu.submit_recorded(&model.decode[0])?;
        Ok(s.elapsed().as_secs_f64() * 1e3)
    })?;
    let rd_ms = median5(|| {
        let s = Instant::now();
        gpu.read_buf(&model.buffers[2], bytemuck::cast_slice_mut(&mut model.logits))?;
        Ok(s.elapsed().as_secs_f64() * 1e3)
    })?;
    let am_ms = median5(|| {
        let s = Instant::now();
        let id = sample::argmax(&model.logits);
        std::hint::black_box(id);
        Ok(s.elapsed().as_secs_f64() * 1e3)
    })?;
    eprintln!(
        "  embed={emb_ms:.3}ms write={wr_ms:.3}ms gpu_decode={gpu_ms:.3}ms read_logits_808k={rd_ms:.3}ms argmax={am_ms:.3}ms TOTAL={:.3}ms ({:.2} tok/s)",
        emb_ms + wr_ms + gpu_ms + rd_ms + am_ms,
        1000.0 / (emb_ms + wr_ms + gpu_ms + rd_ms + am_ms)
    );
    if let Some((short_cmd, _, winner)) = &model.decode_greedy {
        let gg_ms = median5(|| {
            let s = Instant::now();
            gpu.submit_recorded(short_cmd)?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        })?;
        let mut out = [0u32; 1];
        let r4_ms = median5(|| {
            let s = Instant::now();
            gpu.read_buf(winner, bytemuck::cast_slice_mut(&mut out))?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        })?;
        eprintln!(
            "  decode_greedy: embed={emb_ms:.3}ms write={wr_ms:.3}ms gpu_decode_op11={gg_ms:.3}ms read_4b={r4_ms:.3}ms TOTAL={:.3}ms ({:.2} tok/s)",
            emb_ms + wr_ms + gg_ms + r4_ms,
            1000.0 / (emb_ms + wr_ms + gg_ms + r4_ms)
        );
    }

    if let Some(d) = &model.draft {
        eprintln!("\n=== DFlash-2 Propose Breakdown ===");
        for n in [8usize, 16] {
            d.profile_propose(
                &gpu,
                &model.buffers,
                model.hidden,
                model.emb,
                model.emb_type,
                &model.mapping,
                1900,
                n,
            )?;
        }
    }
    Ok(())
}

#[test]
fn tree_attention_op3_and_op17_match_fp32_ref() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (heads, kv) = (32usize, 2usize);
    let tree_n = 16usize;
    // Branching Tree-16 including sibling branches and an unused -2 tail slot.
    let parents: [i32; 16] = [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -2];
    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    anc_masks[0] = 1;
    for r in 1..tree_n {
        let par = parents[r];
        if par == -2 {
            depths[r] = 1;
            anc_masks[r] = 1u32 | (1u32 << r);
        } else {
            let pu = par as usize;
            depths[r] = depths[pu] + 1;
            anc_masks[r] = anc_masks[pu] | (1u32 << r);
        }
    }

    for &(ring, window, pos0) in &[(24usize, 3usize, 20usize), (64usize, 0usize, 19usize)] {
        let total = pos0 + tree_n;
        let mut k_all = vec![0f32; total * kv * 128];
        let mut v_all = vec![0f32; total * kv * 128];
        for t in 0..total {
            for h in 0..kv {
                for d in 0..128 {
                    k_all[(t * kv + h) * 128 + d] =
                        ((t * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * 1.4;
                    v_all[(t * kv + h) * 128 + d] =
                        ((t * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.2;
                }
            }
        }
        let mut q_tree = vec![0f32; tree_n * heads * 128];
        let mut gate_tree = vec![0f32; tree_n * heads * 128];
        for t in 0..tree_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_tree[(t * heads + h) * 128 + d] =
                        ((t * 13 + h * 7 + d) as f32 * 0.11).sin();
                    gate_tree[(t * heads + h) * 128 + d] =
                        ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }

        // Dense FP32 reference using exact logical depth & ancestor bitmask.
        let mut ref_out = vec![0f32; tree_n * heads * 128];
        let rsq = 128f32.sqrt().recip();
        for r in 0..tree_n {
            let q_pos = pos0 + depths[r] as usize;
            let begin = if window > 0 && q_pos + 1 > window {
                q_pos + 1 - window
            } else {
                0
            };
            for h in 0..heads {
                let kvh = h / (heads / kv);
                let q_row = &q_tree[(r * heads + h) * 128..(r * heads + h + 1) * 128];
                let mut scores = Vec::<(usize, f32)>::new();
                for j in begin..pos0 {
                    let k_row = &k_all[(j * kv + kvh) * 128..(j * kv + kvh + 1) * 128];
                    let s: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * rsq * b).sum();
                    scores.push((j, s));
                }
                for c in 0..tree_n {
                    let k_pos = pos0 + depths[c] as usize;
                    if ((anc_masks[r] >> c) & 1) != 0 && k_pos >= begin {
                        let phys = pos0 + c;
                        let k_row = &k_all[(phys * kv + kvh) * 128..(phys * kv + kvh + 1) * 128];
                        let s: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * rsq * b).sum();
                        scores.push((phys, s));
                    }
                }
                let mx = scores.iter().map(|&(_, s)| s).fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                let mut acc = [0.0f32; 128];
                for (phys, s) in scores {
                    let w = (s - mx).exp();
                    sum += w;
                    let v_row = &v_all[(phys * kv + kvh) * 128..(phys * kv + kvh + 1) * 128];
                    for d in 0..128 {
                        acc[d] += w * v_row[d];
                    }
                }
                let g_row = &gate_tree[(r * heads + h) * 128..(r * heads + h + 1) * 128];
                let o_row = &mut ref_out[(r * heads + h) * 128..(r * heads + h + 1) * 128];
                for d in 0..128 {
                    o_row[d] = (acc[d] / sum) / (1.0 + (-g_row[d]).exp());
                }
            }
        }

        let mut frame_words = vec![0u32; FRAME_WORDS as usize];
        frame_words[0] = pos0 as u32;
        frame_words[1] = tree_n as u32;
        frame_words[2] = 2; // tree mode
        for r in 0..tree_n {
            frame_words[8 + r] = pos0 as u32 + depths[r];
            frame_words[264 + r] = anc_masks[r];
        }
        let frame = upload(&gpu, &frame_words)?;
        let q_buf = upload(&gpu, &q_tree)?;
        let gate_buf = upload(&gpu, &gate_tree)?;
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

        for kv_q8 in [false, true] {
            let cache_buf = if kv_q8 {
                // Populate Q8_0 KV cache via OP 2 (linear writes of all `total` physical slots, win=0).
                let cache = gpu.alloc((ring * kv * 68 * 4) as u64)?;
                let ones = upload(&gpu, &vec![1f32; 128])?;
                let inv_f = upload(&gpu, &vec![0f32; 64])?;
                let q_dummy = gpu.alloc((total * heads * 128 * 4) as u64)?;
                // Normalize k_all to unit RMS so OP 2 RMSNorm (eps=0) is exact identity on k_all?
                // Instead, write quantized Q8_0 slots directly in the exact OP 2 layout!
                let mut raw = vec![0u32; ring * kv * 68];
                for phys in (total.saturating_sub(ring))..total {
                    for h in 0..kv {
                        let base = ((phys % ring) * kv + h) * 68;
                        let k_row = &k_all[(phys * kv + h) * 128..(phys * kv + h + 1) * 128];
                        let v_row = &v_all[(phys * kv + h) * 128..(phys * kv + h + 1) * 128];
                        for blk in 0..4 {
                            let ks = &k_row[blk * 32..(blk + 1) * 32];
                            let vs = &v_row[blk * 32..(blk + 1) * 32];
                            let ka = ks.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                            let va = vs.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                            let kd = f16::from_f32((ka / 127.0).min(65504.0));
                            let vd = f16::from_f32((va / 127.0).min(65504.0));
                            let k_inv = if kd.to_f32() > 0.0 { 1.0 / kd.to_f32() } else { 0.0 };
                            let v_inv = if vd.to_f32() > 0.0 { 1.0 / vd.to_f32() } else { 0.0 };
                            for j in 0..8 {
                                let mut kb = [0u8; 4];
                                let mut vb = [0u8; 4];
                                for c in 0..4 {
                                    kb[c] = (ks[j * 4 + c] * k_inv).clamp(-127.0, 127.0).round() as i8 as u8;
                                    vb[c] = (vs[j * 4 + c] * v_inv).clamp(-127.0, 127.0).round() as i8 as u8;
                                }
                                raw[base + blk * 8 + j] = u32::from_le_bytes(kb);
                                raw[base + 34 + blk * 8 + j] = u32::from_le_bytes(vb);
                            }
                            let kd_bits = kd.to_bits() as u32;
                            let vd_bits = vd.to_bits() as u32;
                            let kw_i = base + 32 + blk / 2;
                            let vw_i = base + 66 + blk / 2;
                            if blk % 2 == 0 {
                                raw[kw_i] = (raw[kw_i] & 0xffff_0000) | kd_bits;
                                raw[vw_i] = (raw[vw_i] & 0xffff_0000) | vd_bits;
                            } else {
                                raw[kw_i] = (raw[kw_i] & 0x0000_ffff) | (kd_bits << 16);
                                raw[vw_i] = (raw[vw_i] & 0x0000_ffff) | (vd_bits << 16);
                            }
                        }
                    }
                }
                let _ = (ones, inv_f, q_dummy);
                gpu.write_buf(&cache, bytemuck::cast_slice(&raw))?;
                cache
            } else {
                let mut raw = vec![0u16; ring * kv * 256];
                for phys in (total.saturating_sub(ring))..total {
                    for h in 0..kv {
                        let base = ((phys % ring) * kv + h) * 256;
                        for d in 0..128 {
                            raw[base + d] =
                                f16::from_f32(k_all[(phys * kv + h) * 128 + d]).to_bits();
                            raw[base + 128 + d] =
                                f16::from_f32(v_all[(phys * kv + h) * 128 + d]).to_bits();
                        }
                    }
                }
                upload(&gpu, &raw)?
            };

            let out3 = gpu.alloc((ref_out.len() * 4) as u64)?;
            let out17 = gpu.alloc((ref_out.len() * 4) as u64)?;
            let p3 = pipeline_with_kv(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out3, &frame], kv_q8)?;
            let p17 = pipeline_with_kv(&gpu, 17, 0, &[&q_buf, &cache_buf, &gate_buf, &out17, &frame], kv_q8)?;
            gpu.run_items(
                &[
                    Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, tree_n as u32, true),
                    Item::Dispatch2(&p17, bytemuck::cast_slice(&params), (heads / 4) as u32, tree_n as u32, true),
                ],
                1,
            )?;
            let mut got3 = vec![0f32; ref_out.len()];
            let mut got17 = vec![0f32; ref_out.len()];
            gpu.read_buf(&out3, bytemuck::cast_slice_mut(&mut got3))?;
            gpu.read_buf(&out17, bytemuck::cast_slice_mut(&mut got17))?;

            let max_3_vs_17 = got3
                .iter()
                .zip(&got17)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_3_vs_17 < 1e-5,
                "ring={ring} win={window} q8={kv_q8}: OP 3 vs OP 17 max diff {max_3_vs_17}"
            );
            let tol = if kv_q8 { 3e-2 } else { 2e-3 };
            let max_err = got17
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < tol,
                "ring={ring} win={window} q8={kv_q8}: tree attn max err {max_err} >= {tol}"
            );
        }
    }
    Ok(())
}

#[test]
fn tree_op0_head_ignores_segmented_table_when_flags_is_2() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (k, m, n) = (256usize, 16usize, 4usize);
    let w: Vec<f32> = (0..m * k).map(|i| ((i * 13) as f32 * 0.03).sin()).collect();
    let x: Vec<f32> = (0..n * k).map(|i| ((i * 7 + 3) as f32 * 0.05).cos()).collect();
    let w_buf = upload(&gpu, &w)?;
    let x_buf = upload(&gpu, &x)?;
    let out_lin = gpu.alloc((n * m * 4) as u64)?;
    let out_tree = gpu.alloc((n * m * 4) as u64)?;
    let mut f_lin = vec![0u32; FRAME_WORDS as usize];
    f_lin[1] = n as u32;
    let mut f_tree = f_lin.clone();
    f_tree[2] = 2; // tree mode
    // Put deliberate garbage in f_ext[520..524] so a buggy `f.flags != 0` reads wrong rows.
    for i in 0..n {
        f_tree[520 + i] = (n - 1 - i) as u32;
    }
    let fb_lin = upload(&gpu, &f_lin)?;
    let fb_tree = upload(&gpu, &f_tree)?;
    let p_lin = pipeline(&gpu, 0, 0, &[&w_buf, &x_buf, &out_lin, &fb_lin])?;
    let p_tree = pipeline(&gpu, 0, 0, &[&w_buf, &x_buf, &out_tree, &fb_tree])?;
    let params = [k as u32, m as u32, 1, 0, 0, 0, 0.5f32.to_bits(), 20.0f32.to_bits()];
    gpu.run_items(
        &[
            Item::Dispatch2(&p_lin, bytemuck::cast_slice(&params), (m as u32).div_ceil(8), n as u32, true),
            Item::Dispatch2(&p_tree, bytemuck::cast_slice(&params), (m as u32).div_ceil(8), n as u32, true),
        ],
        1,
    )?;
    let mut got_lin = vec![0f32; n * m];
    let mut got_tree = vec![0f32; n * m];
    gpu.read_buf(&out_lin, bytemuck::cast_slice_mut(&mut got_lin))?;
    gpu.read_buf(&out_tree, bytemuck::cast_slice_mut(&mut got_tree))?;
    assert_eq!(got_tree, got_lin, "OP 0 with f.flags==2 must score row group.y, not f_ext[520+group.y]");
    Ok(())
}

#[test]
fn tree_draft_rope_op9_uses_logical_depth() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (kv, ring, pos0, n) = (8usize, 32usize, 17usize, 4usize);
    let depths = [0u32, 1, 1, 2];
    let k_in: Vec<f32> = (0..n * kv * 128).map(|i| ((i * 19 + 5) as f32 * 0.07).sin()).collect();
    let v_in: Vec<f32> = (0..n * kv * 128).map(|i| ((i * 11 + 3) as f32 * 0.09).cos()).collect();
    let kw: Vec<f32> = (0..128).map(|i| 0.8 + (i as f32 * 0.01)).collect();
    let inv_freq: Vec<f32> = (0..64)
        .map(|i| 500000.0f32.powf(-(i as f32) / 64.0))
        .collect();

    let q_dummy = gpu.alloc(16)?;
    let k_buf = upload(&gpu, &k_in)?;
    let v_buf = upload(&gpu, &v_in)?;
    let kw_buf = upload(&gpu, &kw)?;
    let inv_buf = upload(&gpu, &inv_freq)?;
    let cache_tree = gpu.alloc((ring * kv * 256 * 2) as u64)?;
    let mut frame_tree = vec![0u32; FRAME_WORDS as usize];
    frame_tree[0] = pos0 as u32;
    frame_tree[1] = n as u32;
    frame_tree[2] = 2; // tree mode
    for c in 0..n {
        frame_tree[8 + c] = pos0 as u32 + depths[c];
    }
    let fb_tree = upload(&gpu, &frame_tree)?;
    let p_tree = pipeline(&gpu, 9, 0, &[&q_dummy, &k_buf, &v_buf, &kw_buf, &kw_buf, &cache_tree, &inv_buf, &fb_tree])?;
    let params = [0u32, kv as u32, ring as u32, WINDOW, 1e-5f32.to_bits(), 500000f32.to_bits(), 1f32.to_bits(), 0];
    gpu.run_items(
        &[Item::Dispatch2(&p_tree, bytemuck::cast_slice(&params), kv as u32, n as u32, true)],
        1,
    )?;
    let mut tree_raw = vec![0u16; ring * kv * 256];
    gpu.read_buf(&cache_tree, bytemuck::cast_slice_mut(&mut tree_raw))?;

    // Compare each physical slot (pos0 + c) % ring against a standalone f.flags == 0 call at pos0 + depths[c].
    for c in 0..n {
        let kc = upload(&gpu, &k_in[c * kv * 128..(c + 1) * kv * 128])?;
        let vc = upload(&gpu, &v_in[c * kv * 128..(c + 1) * kv * 128])?;
        let cache_ref = gpu.alloc((ring * kv * 256 * 2) as u64)?;
        let fb_ref = upload(&gpu, &[pos0 as u32 + depths[c], 1u32, 0, 0])?;
        let p_ref = pipeline(&gpu, 9, 0, &[&q_dummy, &kc, &vc, &kw_buf, &kw_buf, &cache_ref, &inv_buf, &fb_ref])?;
        gpu.run_items(
            &[Item::Dispatch2(&p_ref, bytemuck::cast_slice(&params), kv as u32, 1, true)],
            1,
        )?;
        let mut ref_raw = vec![0u16; ring * kv * 256];
        gpu.read_buf(&cache_ref, bytemuck::cast_slice_mut(&mut ref_raw))?;
        let tree_slot = ((pos0 + c) % ring) * kv * 256;
        let ref_slot = ((pos0 + depths[c] as usize) % ring) * kv * 256;
        assert_eq!(
            &tree_raw[tree_slot..tree_slot + kv * 256],
            &ref_raw[ref_slot..ref_slot + kv * 256],
            "OP 9 tree slot {c} (logical pos {}) mismatch",
            pos0 + depths[c] as usize
        );
    }
    Ok(())
}

#[test]
fn compact_tree_kv_ascending_ring_wrap() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (ring, row_words, start) = (12usize, 64usize, 9usize);
    let row_bytes = row_words * 4;
    let init: Vec<u32> = (0..ring)
        .flat_map(|slot| (0..row_words).map(move |w| (slot as u32) * 1000 + w as u32))
        .collect();
    let buf = upload(&gpu, &init)?;

    // Identity path must emit zero copies.
    let mut id_items = Vec::new();
    compact_ring_kv_items(&buf, ring, row_bytes, start, &[0, 1, 2, 3], 4, &mut id_items);
    assert!(id_items.is_empty(), "identity path should emit zero copies");

    // Non-identity path straddling wrap boundary (9, 10, 11, 0, 1, 2, 3, 4).
    let path = [0usize, 2, 5, 7];
    let mut items = Vec::new();
    compact_ring_kv_items(&buf, ring, row_bytes, start, &path, path.len(), &mut items);
    assert_eq!(items.len(), 3);
    gpu.run_items(&items, 1)?;
    let mut got = vec![0u32; ring * row_words];
    gpu.read_buf(&buf, bytemuck::cast_slice_mut(&mut got))?;
    for (r, &src) in path.iter().enumerate() {
        let dst_slot = (start + r) % ring;
        let orig_slot = (start + src) % ring;
        let expected: Vec<u32> = (0..row_words)
            .map(|w| (orig_slot as u32) * 1000 + w as u32)
            .collect();
        assert_eq!(
            &got[dst_slot * row_words..(dst_slot + 1) * row_words],
            expected.as_slice(),
            "compacted slot r={r} (phys {dst_slot}) did not match original src={src} (phys {orig_slot})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "Metal tree overhead microbenchmark; run on an idle Mac"]
fn tree_micro_bench() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    // 1. CPU calibrated tree builder latency (15x16x16 lattice -> Tree-8 / Tree-16 / Tree-32).
    let mut cand_ids = vec![[0u32; 16]; 15];
    let mut unary = vec![[0.0f32; 16]; 15];
    let mut trans = vec![[[0.0f32; 16]; 16]; 15];
    for s in 0..15 {
        for c in 0..16 {
            cand_ids[s][c] = (1000 + s * 32 + c) as u32;
            unary[s][c] = 4.0 - 0.35 * c as f32;
            for p in 0..16 {
                trans[s][p][c] = ((s * 7 + p * 3 + c) as f32 * 0.2).sin();
            }
        }
    }
    let cfg = dflash::TreeConfig {
        enabled: true,
        fixed_size: None,
        inv_temp: 0.65,
        beta0: 1.0,
        beta_deep: 1.0,
        gamma: 1.0,
    };
    eprintln!("=== Glimmer Metal Tree Microbenchmark (real 30B shapes, pos0=2048) ===");
    for sz in [8usize, 16, 32] {
        let mut us = [0f64; 9];
        for sample in &mut us {
            let t0 = Instant::now();
            for _ in 0..100 {
                let t = dflash::build_calibrated_tree_pub(42, sz, 202048, &cand_ids, &unary, &trans, &cfg);
                std::hint::black_box(t);
            }
            *sample = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        }
        us.sort_by(f64::total_cmp);
        eprintln!("  cpu build_calibrated_tree N={sz:2}: {:6.2} us", us[4]);
    }

    fn med5(mut f: impl FnMut() -> Result<f64>) -> Result<f64> {
        let mut ts = [0f64; 5];
        for t in &mut ts {
            *t = f()?;
        }
        ts.sort_by(f64::total_cmp);
        Ok(ts[2])
    }
    // 2. Metal OP 17 tree vs linear vs OP 18 attention (32H / 2KV / D=128, pos0=2048, window=2048, 52 dispatches in 1 recorded cmd).
    let (heads, kv, ring, window, pos0) = (32usize, 2usize, 2112usize, 2048usize, 2048usize);
    let q_buf = gpu.alloc((32 * heads * 128 * 4) as u64)?;
    let gate_buf = gpu.alloc((32 * heads * 128 * 4) as u64)?;
    let out_buf = gpu.alloc((32 * heads * 128 * 4) as u64)?;
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    for kv_q8 in [false, true] {
        let cache_words = if kv_q8 { kv * 68 } else { kv * 128 };
        let cache_buf = gpu.alloc((ring * cache_words * 4) as u64)?;
        let p17 = pipeline_with_kv(&gpu, 17, 0, &[&q_buf, &cache_buf, &gate_buf, &out_buf, &frame_buf], kv_q8)?;
        let p18 = pipeline_with_kv(&gpu, 18, 0, &[&q_buf, &cache_buf, &gate_buf, &out_buf, &frame_buf], kv_q8)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];
        for n in [8usize, 16, 32] {
            let tree = dflash::build_calibrated_tree_pub(42, n, 202048, &cand_ids, &unary, &trans, &cfg);
            let mut f_tree = vec![0u32; FRAME_WORDS as usize];
            f_tree[0] = pos0 as u32;
            f_tree[1] = n as u32;
            f_tree[2] = 2;
            for i in 0..n {
                f_tree[8 + i] = pos0 as u32 + tree.depths[i];
                f_tree[264 + i] = tree.anc_masks[i];
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f_tree))?;
            let it17: Vec<_> = (0..52)
                .map(|_| Item::Dispatch2(&p17, bytemuck::cast_slice(&params), (heads / 4) as u32, n as u32, true))
                .collect();
            let rec17 = gpu.record_items(&it17)?;
            for _ in 0..3 { gpu.submit_recorded(&rec17)?; }
            let t_tree = med5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rec17)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;

            f_tree[2] = 0;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f_tree))?;
            for _ in 0..3 { gpu.submit_recorded(&rec17)?; }
            let t_lin17 = med5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rec17)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;

            let it18: Vec<_> = (0..52)
                .map(|_| Item::Dispatch2(&p18, bytemuck::cast_slice(&params), (heads / 4) as u32, (n as u32).div_ceil(2), true))
                .collect();
            let rec18 = gpu.record_items(&it18)?;
            for _ in 0..3 { gpu.submit_recorded(&rec18)?; }
            let t_lin18 = med5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rec18)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;
            eprintln!(
                "  52L attn kv={} N={n:2}: OP17_tree={t_tree:6.2}ms  OP17_lin={t_lin17:6.2}ms  OP18_lin={t_lin18:6.2}ms",
                if kv_q8 { "Q8_0" } else { "FP16" }
            );
        }
    }

    // 3. Full 52 target + 5 draft KV ascending compaction latency (worst-case non-identity path).
    let mut tgt_bufs = Vec::with_capacity(52);
    for _ in 0..52 {
        tgt_bufs.push(gpu.alloc((ring * kv * 128 * 4) as u64)?);
    }
    let mut dft_bufs = Vec::with_capacity(5);
    for _ in 0..5 {
        dft_bufs.push(gpu.alloc((ring * 8 * 128 * 4) as u64)?);
    }
    for (label, path) in [
        ("emitted=4 (3 copies/layer)", vec![0usize, 2, 4, 7]),
        ("emitted=8 (7 copies/layer)", vec![0usize, 2, 4, 6, 8, 10, 12, 15]),
        ("emitted=16 (15 copies/layer)", vec![0usize, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 19, 21, 23, 25]),
    ] {
        let mut copies = Vec::new();
        for b in &tgt_bufs {
            compact_ring_kv_items(b, ring, kv * 128 * 4, 2040, &path, path.len(), &mut copies);
        }
        for b in &dft_bufs {
            compact_ring_kv_items(b, ring, 8 * 128 * 4, 2040, &path, path.len(), &mut copies);
        }
        for _ in 0..3 { gpu.run_items(&copies, 1)?; }
        let ms = med5(|| {
            let s = Instant::now();
            gpu.run_items(&copies, 1)?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        })?;
        eprintln!("  52L+5L KV compact {label} ({} copies): {ms:6.3} ms", copies.len());
    }
    Ok(())
}

// ── Multimodal rows (`mm_rows`) ───────────────────────────────────────────────

fn enc(embds: Vec<f32>, n_tokens: usize) -> crate::vision::EncodedImage {
    crate::vision::EncodedImage { embds, nx: 1, ny: 1, n_tokens, is_mrope: false, encode_ms: 0.0 }
}

#[test]
fn mm_rows_text_rows_match_embed_row() {
    let mut embed = |id: u32, row: &mut [f32]| {
        for (i, v) in row.iter_mut().enumerate() {
            *v = id as f32 + i as f32;
        }
        Ok(())
    };
    let (ids, embs) = mm_rows(4, 100, 16, 1e-6, &[crate::vision::InputSegment::Text(&[3, 4])], &mut embed).unwrap();
    assert_eq!(ids, vec![3, 4]);
    assert_eq!(embs, vec![3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn mm_rows_image_rows_rmsnorm_and_digest() {
    let img = enc(vec![3.0, 4.0, 0.0, 0.0], 1);
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    let (ids, embs) = mm_rows(4, 1000, 16, 0.0, &[crate::vision::InputSegment::Image(&img)], &mut embed).unwrap();
    assert_eq!(ids, vec![(image_embedding_digest(&img.embds) % 1000) as u32]);
    assert!((embs[0] - 1.2).abs() < 1e-5 && (embs[1] - 1.6).abs() < 1e-5);
}

#[test]
fn mm_rows_image_ids_are_per_row() {
    let img = enc(vec![3.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 2);
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    let (ids, embs) = mm_rows(4, 1000, 16, 0.0, &[crate::vision::InputSegment::Image(&img)], &mut embed).unwrap();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1], "rows of one image should not share a digest id");
    assert_eq!(ids[0], (image_embedding_digest(&[3.0, 4.0, 0.0, 0.0]) % 1000) as u32);
    assert_eq!(ids[1], (image_embedding_digest(&[1.0, 0.0, 0.0, 0.0]) % 1000) as u32);
    // Rows are RMS-normalized in place: [3,4,0,0] -> [1.2,1.6,0,0]; [1,0,0,0] -> [2,0,0,0].
    assert_eq!(embs.len(), 8);
    assert!((embs[0] - 1.2).abs() < 1e-5 && (embs[4] - 2.0).abs() < 1e-5);
    let same = enc(vec![1.0, 2.0, 1.0, 2.0], 2);
    let (ids2, _) = mm_rows(2, 1000, 16, 0.0, &[crate::vision::InputSegment::Image(&same)], &mut embed).unwrap();
    assert_eq!(ids2[0], ids2[1]);
}

#[test]
fn mm_rows_two_images_get_distinct_ids() {
    assert_ne!(image_embedding_digest(&[1.0, 2.0]) % 1_000_000, image_embedding_digest(&[1.0, 3.0]) % 1_000_000);
    assert_eq!(image_embedding_digest(&[1.0, 2.0]), image_embedding_digest(&[1.0, 2.0]));
}

#[test]
fn mm_rows_rejects_bad_shape() {
    let img = enc(vec![1.0, 2.0, 3.0], 2);
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    assert!(mm_rows(2, 10, 16, 1e-6, &[crate::vision::InputSegment::Image(&img)], &mut embed).is_err());
}

#[test]
fn mm_rows_rejects_empty_and_over_ctx() {
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    assert!(mm_rows(2, 10, 16, 1e-6, &[], &mut embed).is_err());
    assert!(mm_rows(2, 10, 2, 1e-6, &[crate::vision::InputSegment::Text(&[1, 2, 3])], &mut embed).is_err());
}

#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_MMPROJ"]
fn mm_real_checkpoint_logits() -> Result<()> {
    let g = Gguf::open(std::path::Path::new(&std::env::var("GLIMMER_GGUF")?))?;
    // `Glimmer::open` picks the Metal 3 streaming device when the trunk is near the working set.
    let (gpu, mut model) = Glimmer::open(&g, 1024, None, 0)?;
    let enc = crate::vision::VisionEncoder::open(
        std::path::Path::new(&std::env::var("GLIMMER_MMPROJ")?),
        &gpu,
    )?;
    let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut png, image::ImageFormat::Png)?;
    let enc_img = enc.encode_image_bytes(&gpu, &png.into_inner())?;
    eprintln!("vision tokens: {} ({:.1} ms)", enc_img.n_tokens, enc_img.encode_ms);
    let segs = [crate::vision::InputSegment::Text(&[1u32, 2, 3]), crate::vision::InputSegment::Image(&enc_img)];
    let (a, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert_eq!(a.len(), model.logits.len());
    assert!(a.iter().all(|x| x.is_finite()));
    model.reset();
    let (b, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5));
    Ok(())
}

// ── Engine-level multimodal paths on a synthetic Glimmer checkpoint ──────────

struct ToyGguf {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl ToyGguf {
    fn str_raw(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn new() -> Self {
        Self { kv: Vec::new(), n_kv: 0, tensors: Vec::new() }
    }
    fn add_str(&mut self, k: &str, v: &str) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        Self::str_raw(&mut self.kv, v);
        self.n_kv += 1;
    }
    fn add_u32(&mut self, k: &str, v: u32) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&4u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_f32(&mut self, k: &str, v: f32) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&6u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes());
        self.kv.extend_from_slice(&7u32.to_le_bytes());
        self.kv.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        self.kv.extend(vals.iter().map(|&b| u8::from(b)));
        self.n_kv += 1;
    }
    /// GGUF dims are `[k, rows]`; `ty` 0 = F32, 1 = F16.
    fn add(&mut self, name: &str, dims: &[u64], ty: u32, data: &[f32]) {
        let bytes: Vec<u8> = match ty {
            0 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            1 => data.iter().flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).collect(),
            _ => unreachable!(),
        };
        self.tensors.push((name.to_string(), dims.to_vec(), ty, bytes));
    }
    fn write(&self, path: &std::path::Path) -> Result<()> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&self.n_kv.to_le_bytes());
        hdr.extend_from_slice(&self.kv);
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur = 0usize;
        for (_, _, _, bytes) in &self.tensors {
            cur = (cur + 31) & !31;
            offsets.push(cur as u64);
            cur += bytes.len();
        }
        for ((name, dims, ty, _), &off) in self.tensors.iter().zip(&offsets) {
            Self::str_raw(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        let base = hdr.len();
        let mut out = hdr;
        out.resize(base + cur, 0);
        for ((_, _, _, bytes), &off) in self.tensors.iter().zip(&offsets) {
            let s = base + off as usize;
            out[s..s + bytes.len()].copy_from_slice(bytes);
        }
        std::fs::write(path, out)?;
        Ok(())
    }
}

fn lcg_vals(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// 52-layer, `h = ff = 256`, `heads = kv = 2`, `vocab = 64` Glimmer GGUF (~52 MB, F16 matrices).
fn toy_glimmer(path: &std::path::Path) -> Result<()> {
    const L: usize = 52;
    const H: usize = 256;
    const FF: usize = 256;
    const HEADS: usize = 2;
    const KV: usize = 2;
    const VOCAB: usize = 64;
    let mut b = ToyGguf::new();
    b.add_str("general.architecture", "muse-glimmer");
    b.add_u32("muse-glimmer.embedding_length", H as u32);
    b.add_u32("muse-glimmer.feed_forward_length", FF as u32);
    b.add_u32("muse-glimmer.attention.head_count", HEADS as u32);
    b.add_u32("muse-glimmer.attention.head_count_kv", KV as u32);
    b.add_u32("muse-glimmer.attention.sliding_window", WINDOW);
    b.add_u32("muse-glimmer.block_count", L as u32);
    b.add_u32("muse-glimmer.vocab_size", VOCAB as u32);
    b.add_u32("muse-glimmer.context_length", 4096);
    b.add_u32("muse-glimmer.attention.key_length", 128);
    b.add_u32("muse-glimmer.attention.value_length", 128);
    b.add_u32("muse-glimmer.rope.dimension_count", 128);
    let pattern: Vec<bool> = (0..L).map(|i| i % 4 != 3).collect();
    b.add_bool_arr("muse-glimmer.attention.sliding_window_pattern", &pattern);
    b.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    b.add_f32("muse-glimmer.rope.freq_base_swa", 10_000.0);
    b.add_f32("muse-glimmer.logit_scale", 1.0);
    b.add_f32("muse-glimmer.final_logit_softcapping", 0.0);
    let qd = (HEADS * 128) as u64;
    let kd = (KV * 128) as u64;
    let ones = |n: usize| vec![1.0f32; n];
    let mut seed = 1u64;
    let mut mat = |b: &mut ToyGguf, name: &str, k: u64, rows: u64| {
        seed += 1;
        b.add(name, &[k, rows], 1, &lcg_vals(seed, (k * rows) as usize, 0.02));
    };
    mat(&mut b, "token_embd.weight", H as u64, VOCAB as u64);
    mat(&mut b, "output.weight", H as u64, VOCAB as u64);
    b.add("output_norm.weight", &[H as u64], 0, &ones(H));
    for i in 0..L {
        let n = |k: &str| format!("blk.{i}.{k}.weight");
        b.add(&n("attn_norm"), &[H as u64], 0, &ones(H));
        mat(&mut b, &n("attn_q"), H as u64, qd);
        mat(&mut b, &n("attn_k"), H as u64, kd);
        mat(&mut b, &n("attn_v"), H as u64, kd);
        mat(&mut b, &n("attn_gate"), H as u64, qd);
        b.add(&n("attn_q_norm"), &[128], 0, &ones(128));
        b.add(&n("attn_k_norm"), &[128], 0, &ones(128));
        mat(&mut b, &n("attn_output"), qd, H as u64);
        b.add(&n("post_attention_norm"), &[H as u64], 0, &ones(H));
        b.add(&n("ffn_norm"), &[H as u64], 0, &ones(H));
        mat(&mut b, &n("ffn_gate"), H as u64, FF as u64);
        mat(&mut b, &n("ffn_up"), H as u64, FF as u64);
        mat(&mut b, &n("ffn_down"), FF as u64, H as u64);
        b.add(&n("post_ffw_norm"), &[H as u64], 0, &ones(H));
    }
    b.write(path)
}

fn toy_image(hidden: usize, seed: f32, n: usize) -> crate::vision::EncodedImage {
    crate::vision::EncodedImage {
        embds: (0..n * hidden).map(|i| seed + (i % 7) as f32 * 0.01).collect(),
        nx: n,
        ny: 1,
        n_tokens: n,
        is_mrope: false,
        encode_ms: 0.0,
    }
}

#[test]
fn mm_engine_image_prompt_paths() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer.gguf");
    toy_glimmer(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::new(&g, &gpu, 1024)?;
    // `enable_auto_history_banks` backs off under LUNATIC_SINGLE_BANK; force two banks for this test.
    model.bank_cache.max_banks = 4;
    let h = model.hidden;
    // 300 image tokens > chunk (64..=256): the prompt spans several prefill chunks.
    let a = toy_image(h, 0.10, 300);
    let b = toy_image(h, 0.90, 300);
    let text = [1u32, 2, 3];
    let segs = [crate::vision::InputSegment::Text(&text), crate::vision::InputSegment::Image(&a)];
    let (l1, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert_eq!(l1.len(), model.logits.len());
    assert!(l1.iter().all(|v| v.is_finite()));
    assert_eq!(model.bank_cache.banks.len(), 1, "image prompt should open a history bank");
    assert_eq!(model.bank_cache.banks[0].tokens.len(), text.len() + a.n_tokens);
    // A different image at the same position has different digest ids: it shares only the text
    // prefix, forks into a second bank, and changes the logits.
    let segs_b = [crate::vision::InputSegment::Text(&text), crate::vision::InputSegment::Image(&b)];
    let (lb, _) = model.eval_logits_mm(&gpu, &segs_b)?;
    assert!(l1.iter().zip(&lb).any(|(x, y)| (x - y).abs() > 1e-4), "different image gave identical logits");
    assert_eq!(model.bank_cache.banks.len(), 2, "diverging image prompt should fork a new bank");
    assert_eq!(model.active_bank, Some(1));
    assert_eq!(model.bank_cache.banks[1].tokens.len(), text.len() + b.n_tokens);
    // Back to image `a`: its bank is restored by a GPU copy (not a live hit) and reproduces l1.
    let (l2, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert_eq!(model.active_bank, Some(0));
    assert_eq!(model.bank_cache.banks.len(), 2, "restoring must not fork a third bank");
    assert!(l1.iter().zip(&l2).all(|(x, y)| (x - y).abs() < 1e-5), "bank restore of image `a` diverged");
    // And image `b` again restores its own bank.
    let (lb2, _) = model.eval_logits_mm(&gpu, &segs_b)?;
    assert_eq!(model.active_bank, Some(1));
    assert!(lb.iter().zip(&lb2).all(|(x, y)| (x - y).abs() < 1e-5), "bank restore of image `b` diverged");
    // Image `a` plus one text token continues from image `a`'s bank and matches a cold run.
    let text4 = [4u32];
    let segs_a4 = [
        crate::vision::InputSegment::Text(&text),
        crate::vision::InputSegment::Image(&a),
        crate::vision::InputSegment::Text(&text4),
    ];
    let (warm_a4, _) = model.eval_logits_mm(&gpu, &segs_a4)?;
    model.reset();
    let (cold_a4, _) = model.eval_logits_mm(&gpu, &segs_a4)?;
    assert!(
        warm_a4.iter().zip(&cold_a4).all(|(x, y)| (x - y).abs() < 1e-5),
        "continuing an image prompt diverged from the cold run"
    );
    // Two images in one prompt.
    let segs_2 = [
        crate::vision::InputSegment::Image(&a),
        crate::vision::InputSegment::Text(&text),
        crate::vision::InputSegment::Image(&b),
    ];
    let (l4, _) = model.eval_logits_mm(&gpu, &segs_2)?;
    assert!(l4.iter().all(|v| v.is_finite()));
    // Sampled generation with an image prompt is deterministic for a fixed seed.
    let cfg = sample::SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.01 };
    model.reset();
    let mut t1 = Vec::new();
    let n = model.generate_stream_mm(&gpu, &segs, 6, Some((&cfg, 7)), None, &[], &mut |t| {
        t1.push(t);
        true
    })?;
    assert_eq!((n, t1.len()), (6, 6));
    model.reset();
    let mut t2 = Vec::new();
    model.generate_stream_mm(&gpu, &segs, 6, Some((&cfg, 7)), None, &[], &mut |t| {
        t2.push(t);
        true
    })?;
    assert_eq!(t1, t2);
    // A text-only request right after a multimodal one matches a cold text run.
    model.reset();
    let (cold, _) = model.eval_logits(&gpu, &text)?;
    let _ = model.eval_logits_mm(&gpu, &segs)?;
    let (warm, _) = model.eval_logits(&gpu, &text)?;
    assert!(
        cold.iter().zip(&warm).all(|(x, y)| (x - y).abs() < 2e-2),
        "text logits changed after an image prompt"
    );
    // Prompt filling the whole context: one token can still be emitted from the prefill logits.
    let full = toy_image(h, 0.30, 1024 - text.len());
    let segs_full = [crate::vision::InputSegment::Text(&text), crate::vision::InputSegment::Image(&full)];
    model.reset();
    let n = model.generate_stream_mm(&gpu, &segs_full, 4, None, None, &[], &mut |_| true)?;
    assert_eq!(n, 1);
    Ok(())
}
