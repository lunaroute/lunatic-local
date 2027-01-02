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
fn swa_anchor_prefix_reuse_covers_long_followup_and_new_question() {
    let swa_ring = (WINDOW + 1024) as usize; // 3072
    let prompt_len = 36_151usize;
    let gen_len = 1_500usize;
    let tokens: Vec<u32> = (0..(prompt_len + gen_len) as u32).collect();

    // After generating 1500 tokens, the tip SWA ring evicted prompt_end's window.
    let tip_oldest = tokens.len() - swa_ring;
    let mut followup = tokens[..prompt_len].to_vec();
    followup.extend_from_slice(&[999_001, 999_002, 999_003]);
    assert_eq!(
        snapshot_reusable(&tokens, tokens.len(), tip_oldest, swa_ring, &followup, true),
        0,
        "tip ring after 1500-token generation cannot serve prompt_end followup"
    );

    // The preserved prompt_anchor at prompt_len serves BOTH longctx_followup (h=36,151)
    // AND longctx_new_question (diverges 23 tokens before end, h=36,128) AND up to swa_free=1024 tokens back!
    let anchor_oldest = prompt_len - swa_ring;
    assert_eq!(
        snapshot_reusable(&tokens, prompt_len, anchor_oldest, swa_ring, &followup, true),
        prompt_len
    );
    let mut new_q = tokens[..prompt_len - 23].to_vec();
    new_q.extend_from_slice(&[888_001, 888_002]);
    assert_eq!(
        snapshot_reusable(&tokens, prompt_len, anchor_oldest, swa_ring, &new_q, true),
        prompt_len - 23
    );

    // Exact slack boundary: h = anchor_oldest + (WINDOW - 1) = prompt_len - 1025 is valid,
    // while h - 1 = prompt_len - 1026 was overwritten in the ring and MUST return 0.
    let min_valid_h = anchor_oldest + WINDOW as usize - 1;
    let mut at_boundary = tokens[..min_valid_h].to_vec();
    at_boundary.push(777_001);
    assert_eq!(
        snapshot_reusable(&tokens, prompt_len, anchor_oldest, swa_ring, &at_boundary, true),
        min_valid_h
    );
    let mut past_boundary = tokens[..min_valid_h - 1].to_vec();
    past_boundary.push(777_002);
    assert_eq!(
        snapshot_reusable(&tokens, prompt_len, anchor_oldest, swa_ring, &past_boundary, true),
        0
    );
}

#[test]
#[ignore = "set GLIMMER_GGUF to verify SwaAnchor prefix cache parity past swa_ring"]
fn swa_anchor_long_followup_and_new_question_parity() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let mg = Gguf::open(std::path::Path::new(&model_path))?;
    let gpu = Gpu::new()?;
    let mut model = Glimmer::new(&mg, &gpu, 4608)?;
    model.enable_auto_history_banks(&gpu);
    assert!(model.bank_cache.max_banks >= 2, "expected auto history banks enabled");

    // 1. Long prompt > swa_ring (3072): creates bank[0] + prompt_anchor at 3200.
    let prompt_len = (model.swa_ring as usize) + 128;
    let prompt: Vec<u32> = (0..prompt_len).map(|i| 10 + (i % 500) as u32).collect();
    let (_, hit0) = model.eval_logits(&gpu, &prompt)?;
    assert_eq!(hit0, 0);

    // 2. Simulate 1200-token generation advancing tip oldest past prompt_end - (WINDOW - 1),
    //    syncing into bank[0] without clobbering prompt_anchor.
    let mut extended = prompt.clone();
    extended.extend((0..1200u32).map(|i| 600 + (i % 200)));
    for chunk in extended[prompt_len..].chunks(model.chunk as usize) {
        model.run_projected(&gpu, chunk, false, VerifyMode::None, Projection::for_rows(chunk.len() as u32), false, None)?;
    }
    model.live_saved_logits = None;
    model.sync_kv_bank(&gpu, false)?;
    assert!(
        model.oldest > prompt_len - (WINDOW as usize - 1),
        "live oldest {} must have evicted prompt_len {} window",
        model.oldest,
        prompt_len
    );

    // 3. Followup at prompt_end must hit prompt_anchor (hit == prompt_len) and match cold logits!
    let mut followup = prompt.clone();
    followup.extend_from_slice(&[701, 702, 703]);
    assert_eq!(model.reusable_prefix_len(&followup), prompt_len);
    let (fu_logits, fu_hit) = model.eval_logits(&gpu, &followup)?;
    assert_eq!(fu_hit, prompt_len, "followup should hit prompt_anchor at {prompt_len}");

    // 4. Branching new_question 23 tokens before prompt_end must ALSO hit prompt_anchor and match cold!
    let branch_len = prompt_len - 23;
    let mut new_q = prompt[..branch_len].to_vec();
    new_q.extend_from_slice(&[801, 802, 803]);
    assert_eq!(model.reusable_prefix_len(&new_q), branch_len);
    let (nq_logits, nq_hit) = model.eval_logits(&gpu, &new_q)?;
    assert_eq!(nq_hit, branch_len, "new_question should hit prompt_anchor at {branch_len}");

    // Compare against fresh prefix-primed runs from reset() (identical chunk boundaries -> bit-exact!)
    // as well as argmax agreement with fully cold evaluation.
    model.reset();
    model.prime_prefix(&gpu, &prompt)?;
    let (fu_ref, _) = model.eval_logits(&gpu, &followup)?;
    model.reset();
    model.prime_prefix(&gpu, &prompt[..branch_len])?;
    let (nq_ref, _) = model.eval_logits(&gpu, &new_q)?;
    let fu_diff = fu_logits.iter().zip(&fu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let nq_diff = nq_logits.iter().zip(&nq_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("SwaAnchor parity: followup hit={fu_hit} max_diff={fu_diff:.6}, new_q hit={nq_hit} max_diff={nq_diff:.6}");
    assert_eq!(fu_diff, 0.0, "followup anchor logits differed from fresh prefix: {fu_diff}");
    assert_eq!(nq_diff, 0.0, "new_question anchor logits differed from fresh prefix: {nq_diff}");

    // 5. Regression for live_swa_ok: eval_logits(P) -> eval_logits_batch(P, ...) advancing self.oldest ->
    //    exact eval_logits(P) must never rewind self.oldest backwards while keeping live SWA untouched.
    model.reset();
    let (_, _) = model.eval_logits(&gpu, &prompt)?;
    let suf_a = [901u32; 40];
    let suf_b = [902u32; 40];
    let _ = model.eval_logits_batch(&gpu, &prompt, &[&suf_a, &suf_b])?;
    let oldest_after_batch = model.oldest;
    assert!(oldest_after_batch > prompt_len - (model.swa_ring as usize));
    let (_, exact_hit) = model.eval_logits(&gpu, &prompt)?;
    assert_eq!(exact_hit, prompt_len);
    assert!(
        model.oldest >= oldest_after_batch,
        "restore_best_bank rewound self.oldest from {oldest_after_batch} to {}",
        model.oldest
    );
    Ok(())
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
            batch_pipe: None,
            tiled: Some([make(12)?, make(10)?, make(5)?, make(6)?]),
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: None,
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
    let mut model = Glimmer::new(&mg, &gpu, 3200)?;
    // 1. Edge cases: empty suffixes, empty suffix Err, ctx overflow Err, empty prefix, Q=1
    assert!(model.eval_logits_batch(&gpu, &[1, 2, 3], &[])?.0.is_empty());
    assert!(model.eval_logits_batch(&gpu, &[1, 2, 3], &[&[]]).is_err());
    let overflow: Vec<u32> = vec![1; 3201];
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
    model.reset();
    let (rep, _) = model.eval_logits_batch(&gpu, &prefix, &[&s1, &s2, &s1, &s2])?;
    let dup_delta = rep[0].iter().zip(&rep[2]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(dup_delta < 1e-5, "prefix state mutated across segments: {dup_delta}");
    // 5. Interleaved follow-up eval_logits + generate sharing prefix cleanly
    let mut follow_ids = prefix.clone();
    follow_ids.extend_from_slice(&s1);
    let (follow_logits, fhit) = model.eval_logits(&gpu, &follow_ids)?;
    assert_eq!(fhit, prefix.len());
    let f_delta = follow_logits.iter().zip(&rep[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(f_delta < tol, "follow-up eval_logits corrupted vs batched rep[0]: {f_delta}");
    assert_eq!(sample::argmax(&follow_logits), sample::argmax(&expected[0]));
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
    // Derive prefix2 length from `model.swa_ring` (WINDOW + chunk = 2304 for chunk=256, 3072 for chunk=1024)
    // so the 16-token batch always wraps slots 0..12 regardless of the selected prefill chunk size.
    let wrap_prefix_len = (model.swa_ring as usize).saturating_sub(4);
    let prefix2: Vec<u32> = (0..wrap_prefix_len).map(|i| 1 + (i % 200) as u32).collect();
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
    let scfg = sample::SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.01, presence_penalty: 0.0 };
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
        let sampled_mode = VerifyMode::sampled(!drafted.kv_paged);
        // Recorded width and a dynamically dispatched tail, including their KV handoff.
        for range in [0..8, 8..11] {
            drafted.run_inner(&gpu_draft, &seq_out[range.clone()], true, sampled_mode)?;
            let vocab = drafted.logits.len();
            let mut rows = vec![0f32; range.len() * vocab];
            gpu_draft.read_buf(&drafted.buffers[2], bytemuck::cast_slice_mut(&mut rows))?;
            for (i, row) in range.zip(rows.chunks_exact(vocab)) {
                if !drafted.kv_paged {
                    assert!(row == reference_rows[i].as_slice(), "Q8 sampled verification changed logits at row {i}");
                } else {
                    let scale = f32::from_bits(drafted.head_params[6]);
                    let cap = f32::from_bits(drafted.head_params[7]);
                    let mapped: Vec<f32> = if !drafted.head_is_q4ku && (scale > 0.0 || cap > 0.0) {
                        row.iter()
                            .map(|&v| {
                                let x = if scale > 0.0 { v * scale } else { v };
                                if cap > 0.0 { cap * (x / cap).tanh() } else { x }
                            })
                            .collect()
                    } else {
                        row.to_vec()
                    };
                    let top_got = mapped.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                    let top_ref = reference_rows[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                    let mut esq = 0.0f64;
                    let mut rsq = 0.0f64;
                    for (&a, &b) in mapped.iter().zip(&reference_rows[i]) {
                        let d = (a - b) as f64;
                        esq += d * d;
                        rsq += (b as f64) * (b as f64);
                    }
                    let rel_rmse = (esq / rsq.max(1e-12)).sqrt();
                    assert!(
                        mapped.iter().all(|v| v.is_finite()) && top_got == top_ref && rel_rmse < 0.10,
                        "Paged INT8 sampled verification diverged at row {i}: top={top_got} vs {top_ref}, rel_rmse={rel_rmse:.5}"
                    );
                }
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
    let prof_ctx: u32 = std::env::var("GLIMMER_PROFILE_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2560);
    let mg = Gguf::open(std::path::Path::new(&model_path))?;
    let (gpu, mut model) = Glimmer::open(
        &mg,
        prof_ctx,
        draft_path.as_deref().map(std::path::Path::new),
        usize::MAX,
    )?;
    let pre_steps = model.pre_steps;
    let steps_per_layer = model.layer_steps;
    let names: Vec<&str> = if steps_per_layer == 9 {
        vec![
            "0_attn_qkvg",
            "1_op2_rope_kv",
            "2_op3_attn",
            "3_att_quant",
            "4_attn_out",
            "5_op24_post_attn",
            "6_ffn_fused_gu_q",
            "7_ffn_down",
            "8_op24_post_ffn",
        ]
    } else if steps_per_layer == 12 {
        vec![
            "0_attn_q",
            "1_attn_k",
            "2_attn_v",
            "3_attn_gate",
            "4_op2_rope_kv",
            "5_op3_attn",
            "6_att_quant",
            "7_attn_out",
            "8_op24_post_attn",
            "9_ffn_fused_gu_q",
            "10_ffn_down",
            "11_op24_post_ffn",
        ]
    } else if steps_per_layer == 16 {
        vec![
            "0_qkv_quant",
            "1_attn_q",
            "2_attn_k",
            "3_attn_v",
            "4_attn_gate",
            "5_op2_rope_kv",
            "6_op3_attn",
            "7_att_quant",
            "8_attn_out",
            "9_op14_post_attn",
            "10_ffn_quant",
            "11_ffn_gate",
            "12_ffn_up_swiglu",
            "13_a_quant",
            "14_ffn_down",
            "15_op14_post_ffn",
        ]
    } else {
        assert_eq!(steps_per_layer, 13, "expected 13 or 16 steps/layer, got {steps_per_layer}");
        vec![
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
        ]
    };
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
    let head_start = model.steps.len() - model.head_steps;
    let warm_pos: usize = if prof_ctx >= 34000 { 32768 } else { 1900 };
    let warmup_ids: Vec<u32> = (0..warm_pos).map(|i| 1 + (i % 500) as u32).collect();
    let t_warm = Instant::now();
    model.prime_prefix(&gpu, &warmup_ids)?;
    eprintln!(
        "Primed {warm_pos} tokens in {:.2} s ({:.1} tok/s), kv_q8={}, chunk={}",
        t_warm.elapsed().as_secs_f64(),
        warm_pos as f64 / t_warm.elapsed().as_secs_f64(),
        model.is_kv_q8(),
        model.chunk
    );

    let chunk_n = model.chunk;
    let cases: Vec<(String, u32, u32)> = if prof_ctx >= 34000 {
        vec![
            ("N=1_pos32768".into(), 1, 32768),
            ("N=16_pos32768".into(), 16, 32768),
            (format!("N={chunk_n}_pos1536"), chunk_n, 1536),
            (format!("N={chunk_n}_pos32768"), chunk_n, 32768),
        ]
    } else {
        vec![
            ("N=1_pos128".into(), 1, 128),
            ("N=1_pos1900".into(), 1, 1900),
            ("N=8_pos1900".into(), 8, 1900),
            ("N=16_pos1900".into(), 16, 1900),
            (format!("N={chunk_n}_pos1536"), chunk_n, 1536),
        ]
    };
    for (label, n, pos) in cases {
        eprintln!("\n=== {label} (52 layers) ===");
        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[pos, n, 0, 0]))?;
        let mut total = 0f64;
        // Initial norm (+ quant_act when fused)
        let pre_items: Vec<_> = model.steps[..pre_steps].iter().map(|s| s.item(n)).collect();
        let rec0 = gpu.record_items(&pre_items)?;
        let t0 = median5(|| {
            let s = Instant::now();
            gpu.submit_recorded(&rec0)?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        })?;
        total += t0;
        eprintln!("  {:<20}: {:7.3} ms", "pre_attn_norm", t0);

        for (si, name) in names.iter().enumerate() {
            let mut items = Vec::with_capacity(104);
            let mode = if n == 8 || n == 16 { AttnMode::Tree } else { AttnMode::Causal };
            for l in 0..52 {
                model.steps[pre_steps + l * steps_per_layer + si].push_items(n, None, mode, pos >= 256, &mut items);
            }
            let rec = gpu.record_items(&items)?;
            let ms = median5(|| {
                let s = Instant::now();
                gpu.submit_recorded(&rec)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            })?;
            total += ms;
            eprintln!("  {:<20}: {:7.3} ms", name, ms);
            if *name == "6_op3_attn" || *name == "5_op3_attn" || *name == "2_op3_attn" {
                let mut swa_items = Vec::new();
                let mut glob_items = Vec::new();
                for l in 0..52 {
                    let st = &model.steps[pre_steps + l * steps_per_layer + si];
                    if st.params[3] != 0 {
                        st.push_items(n, None, mode, pos >= 256, &mut swa_items);
                    } else {
                        st.push_items(n, None, mode, pos >= 256, &mut glob_items);
                    }
                }
                let rec_s = gpu.record_items(&swa_items)?;
                let rec_g = gpu.record_items(&glob_items)?;
                let ms_s = median5(|| { let s = Instant::now(); gpu.submit_recorded(&rec_s)?; Ok(s.elapsed().as_secs_f64() * 1e3) })?;
                let ms_g = median5(|| { let s = Instant::now(); gpu.submit_recorded(&rec_g)?; Ok(s.elapsed().as_secs_f64() * 1e3) })?;
                eprintln!("    -> SWA(40L)={ms_s:7.3} ms  Global(12L)={ms_g:7.3} ms");
            }
        }
        if n == model.chunk {
            if let Some(d) = model.draft.as_ref() {
                let d_items: Vec<_> = d.encode_iter().map(|s| s.item(n)).collect();
                let rec_d = gpu.record_items(&d_items)?;
                let ms_d = median5(|| { let s = Instant::now(); gpu.submit_recorded(&rec_d)?; Ok(s.elapsed().as_secs_f64() * 1e3) })?;
                eprintln!("  {:<20}: {:7.3} ms", "draft_encode_5L", ms_d);
            }
        }

        // Output head (only when N=1 for 1-row buffer, or verify_head when draft loaded)
        let mut head_ms = 0f64;
        if n == 1 {
            let h_items: Vec<_> = model.steps[head_start..].iter().map(|s| s.item(1)).collect();
            let rech = gpu.record_items(&h_items)?;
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
        } else if n == model.chunk && model.prefill_chunk.is_some() {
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
    let cfg = sample::SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.01, presence_penalty: 0.0 };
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

fn make_uniform_q4_k_bytes(k: usize, m: usize, seed: u32) -> Vec<u8> {
    assert_eq!(k % 256, 0);
    assert_eq!(m % 64, 0);
    let nb = k / 256;
    let mut bytes = vec![0u8; m * nb * 144];
    for r in 0..m {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            let blk = &mut bytes[off..off + 144];
            let idx = (r * nb + b) as u32 ^ seed;
            let d = f16::from_f32(0.0005 + ((idx % 13) as f32) * 0.0001);
            let dmin = f16::from_f32(0.0004 + (((idx / 7) % 11) as f32) * 0.0001);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            let sc = ((idx % 45) + 5) as u8; // 6-bit 0..63
            let mn = (((idx / 3) % 45) + 5) as u8;
            let sc_lo = sc & 63;
            let mn_lo = mn & 63;
            let sc_hi = sc >> 4;
            let mn_hi = mn >> 4;
            for j in 0..4 {
                blk[4 + j] = sc_lo | (sc_hi << 6);
                blk[8 + j] = mn_lo | (mn_hi << 6);
                blk[12 + j] = (sc & 0xF) | ((mn & 0xF) << 4);
            }
            for j in 0..128 {
                blk[16 + j] = ((idx.wrapping_mul(17) + (j as u32).wrapping_mul(191) + r as u32) & 0xFF) as u8;
            }
        }
    }
    bytes
}

fn set_uniform_q4_k_scales(blk: &mut [u8], d: f32, dmin: f32, sc: u8, mn: u8) {
    blk[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    blk[2..4].copy_from_slice(&f16::from_f32(dmin).to_le_bytes());
    let (sc, mn) = (sc & 63, mn & 63);
    for j in 0..4 {
        blk[4 + j] = sc | ((sc >> 4) << 6);
        blk[8 + j] = mn | ((mn >> 4) << 6);
        blk[12 + j] = (sc & 15) | ((mn & 15) << 4);
    }
}

#[test]
fn q4ku_block_is_uniform_rejects_half_overflow() {
    let mut blk = make_uniform_q4_k_bytes(256, 64, 11)[..144].to_vec();
    assert!(q4ku::block_is_uniform(&blk));

    // Uniform sc0 = 63, d = 2048.0 -> d * sc0 = 129024.0 > 65504.0 (half::INFINITY).
    let mut ov_d = blk.clone();
    set_uniform_q4_k_scales(&mut ov_d, 2048.0, 0.5, 63, 1);
    assert!(!q4ku::block_is_uniform(&ov_d), "d * sc0 half overflow must be rejected");

    // Uniform mn0 = 63, dmin = 2048.0 -> -dmin * mn0 = -129024.0 < -65504.0.
    let mut ov_m = blk.clone();
    set_uniform_q4_k_scales(&mut ov_m, 0.5, 2048.0, 1, 63);
    assert!(!q4ku::block_is_uniform(&ov_m), "-dmin * mn0 half overflow must be rejected");

    // Non-uniform block still rejected.
    blk[5] ^= 1;
    assert!(!q4ku::block_is_uniform(&blk));
}

#[test]
fn q4ku_repack_detects_uniform_and_rejects_non_uniform() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !gpu.has_metal4() || !gpu.has_nax() {
        return Ok(());
    }
    let (k, m) = (512usize, 128usize);
    let mut raw = make_uniform_q4_k_bytes(k, m, 11);
    let repacked = q4ku::try_repack_slice(&gpu, &raw, k as u32, m as u32, None)?;
    assert!(repacked.is_some(), "uniform Q4_K must repack cleanly");

    // Mutate an interior non-CPU-probed block (`bi = 3`, not in {0, 1, nb/2, nb-1}) so GPU OP 0 must catch it.
    let mut raw_interior = raw.clone();
    raw_interior[3 * 144 + 5] ^= 1;
    let rejected_gpu = q4ku::try_repack_slice(&gpu, &raw_interior, k as u32, m as u32, None)?;
    assert!(rejected_gpu.is_none(), "GPU OP 0 must reject non-uniform interior block");

    // Mutate high-subgroup packed byte `blk[12..16]` in interior block `bi = 5`.
    let mut raw_hi = raw.clone();
    raw_hi[5 * 144 + 13] ^= 1;
    let rejected_hi = q4ku::try_repack_slice(&gpu, &raw_hi, k as u32, m as u32, None)?;
    assert!(rejected_hi.is_none(), "GPU OP 0 must reject non-uniform high-subgroup scale/min");

    // Uniform interior block whose d * sc0 overflows FP16 (> 65504) must be rejected by GPU OP 0.
    let mut raw_ov = raw.clone();
    set_uniform_q4_k_scales(&mut raw_ov[3 * 144..4 * 144], 2048.0, 0.5, 63, 1);
    let rejected_ov = q4ku::try_repack_slice(&gpu, &raw_ov, k as u32, m as u32, None)?;
    assert!(rejected_ov.is_none(), "GPU OP 0 must reject half-overflowing uniform scale");

    // Mutate last block (CPU fast probe).
    let last_blk = raw.len() - 144;
    raw[last_blk + 5] ^= 1;
    let rejected = q4ku::try_repack_slice(&gpu, &raw, k as u32, m as u32, None)?;
    assert!(rejected.is_none(), "non-uniform Q4_K block must be rejected");
    Ok(())
}

#[test]
fn q4ku_nax_matches_fp32_across_tile_widths() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !gpu.has_metal4() || !gpu.has_nax() {
        return Ok(());
    }
    let (k, m) = (512usize, 128usize);
    let raw_w = make_uniform_q4_k_bytes(k, m, 7);
    let raw_u = make_uniform_q4_k_bytes(k, m, 29);
    let qw = q4ku::try_repack_slice(&gpu, &raw_w, k as u32, m as u32, None)?.expect("uniform w");
    let qu = q4ku::try_repack_slice(&gpu, &raw_u, k as u32, m as u32, None)?.expect("uniform u");

    let max_n = 128usize;
    let inputs: Vec<f32> = (0..max_n * k)
        .map(|i| (i as f32 * 0.37).sin() + 0.3 * (i as f32 * 0.11).cos())
        .collect();
    let x_buf = upload(&gpu, &inputs)?;
    let codes_buf = gpu.alloc((max_n * k) as u64)?;
    let scales_buf = gpu.alloc(((k / 64) * max_n * 8) as u64)?;
    let out_buf = gpu.alloc((max_n * m * 4) as u64)?;
    let frame_buf = gpu.alloc(16)?;

    let p_quant = q4ku::bind_quant_act(&gpu, &x_buf, &codes_buf, &scales_buf, &frame_buf)?;
    let p_w = q4ku::bind_matmul(&gpu, &qw, &codes_buf, &scales_buf, &out_buf, &out_buf, &frame_buf, k as u32, m as u32, q4ku::Epilogue::None)?;
    let p_u_swiglu = q4ku::bind_matmul(&gpu, &qu, &codes_buf, &scales_buf, &out_buf, &out_buf, &frame_buf, k as u32, m as u32, q4ku::Epilogue::SwiGluInPlace)?;
    let p_w_head = q4ku::bind_matmul(&gpu, &qw, &codes_buf, &scales_buf, &out_buf, &out_buf, &frame_buf, k as u32, m as u32, q4ku::Epilogue::HeadSoftcap { scale: 0.2, cap: 20.0 })?;

    let fmt = quant::Canonical::Q4K;
    let row_bytes = (k / 256) * 144;
    let mut ref_w = vec![0f32; m * k];
    let mut ref_u = vec![0f32; m * k];
    for r in 0..m {
        quant::dequant_row(fmt, &raw_w[r * row_bytes..(r + 1) * row_bytes], &mut ref_w[r * k..(r + 1) * k]);
        quant::dequant_row(fmt, &raw_u[r * row_bytes..(r + 1) * row_bytes], &mut ref_u[r * k..(r + 1) * k]);
    }

    let mut row0_m1 = vec![0f32; m];
    let mut unseg_n32 = vec![0f32; 32 * m];
    for &n in &[1usize, 5, 8, 13, 16, 25, 32, 37, 64, 128] {
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
        let qp = q4ku::quant_act_params(k as u32, 0, 0, max_n as u32);
        let mp = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None);
        let items = [
            q4ku::quant_act_item(&p_quant, &qp, k as u32, n as u32, true),
            q4ku::matmul_item(&p_w, &mp, n as u32, k as u32, m as u32, false, true),
        ];
        gpu.run_items(&items, 1)?;
        let mut got = vec![0f32; n * m];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;

        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for t in 0..n {
            for r in 0..m {
                let expected: f32 = ref_w[r * k..(r + 1) * k]
                    .iter()
                    .zip(&inputs[t * k..(t + 1) * k])
                    .map(|(a, b)| a * b)
                    .sum();
                let diff = (got[t * m + r] - expected) as f64;
                err_sq += diff * diff;
                ref_sq += (expected as f64) * (expected as f64);
            }
        }
        let rel_rmse = (err_sq / ref_sq.max(1e-12)).sqrt();
        assert!(rel_rmse < 0.015, "q4ku N={n} rel_rmse={rel_rmse:.5} too high");
        if n == 1 {
            row0_m1.copy_from_slice(&got[..m]);
        } else if n == 32 {
            unseg_n32.copy_from_slice(&got);
        } else if n == 16 {
            let max_drift = row0_m1
                .iter()
                .zip(&got[..m])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_drift < 1e-4, "M=1 vs M=16 drift {max_drift} exceeds 1e-4");
        }
    }

    // Fused SwiGLU (`gate` + `up` -> `silu(gate) * up`) at N=16 and N=64
    for &n in &[16usize, 64] {
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
        let qp = q4ku::quant_act_params(k as u32, 0, 0, max_n as u32);
        let mp_g = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None);
        let mp_u = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::SwiGluInPlace);
        let items = [
            q4ku::quant_act_item(&p_quant, &qp, k as u32, n as u32, true),
            q4ku::matmul_item(&p_w, &mp_g, n as u32, k as u32, m as u32, false, true),
            q4ku::matmul_item(&p_u_swiglu, &mp_u, n as u32, k as u32, m as u32, false, true),
        ];
        gpu.run_items(&items, 1)?;
        let mut got = vec![0f32; n * m];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for t in 0..n {
            for r in 0..m {
                let g: f32 = ref_w[r * k..(r + 1) * k].iter().zip(&inputs[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                let u: f32 = ref_u[r * k..(r + 1) * k].iter().zip(&inputs[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                let expected = (g / (1.0 + (-g).exp())) * u;
                let diff = (got[t * m + r] - expected) as f64;
                err_sq += diff * diff;
                ref_sq += (expected as f64) * (expected as f64);
            }
        }
        let rel_rmse = (err_sq / ref_sq.max(1e-12)).sqrt();
        assert!(rel_rmse < 0.02, "q4ku fused SwiGLU N={n} rel_rmse={rel_rmse:.5} too high");
    }

    // Head softcap at last row of N=13 (x_off = u32::MAX -> f.n - 1)
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 13u32, 0, 0]))?;
    let qp = q4ku::quant_act_params(k as u32, u32::MAX, 1, max_n as u32);
    let mp = q4ku::matmul_params(k as u32, m as u32, u32::MAX, 1, max_n as u32, q4ku::Epilogue::HeadSoftcap { scale: 0.2, cap: 20.0 });
    let items = [
        q4ku::quant_act_item(&p_quant, &qp, k as u32, 1, true),
        q4ku::matmul_item(&p_w_head, &mp, 1, k as u32, m as u32, false, true),
    ];
    gpu.run_items(&items, 1)?;
    let mut got = vec![0f32; m];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for r in 0..m {
        let dot: f32 = ref_w[r * k..(r + 1) * k].iter().zip(&inputs[12 * k..13 * k]).map(|(a, b)| a * b).sum();
        let expected = 20.0 * (0.2 * dot / 20.0).clamp(-10.0, 10.0).tanh();
        let diff = (got[r] - expected) as f64;
        err_sq += diff * diff;
        ref_sq += (expected as f64) * (expected as f64);
    }
    let rel_rmse = (err_sq / ref_sq.max(1e-12)).sqrt();
    assert!(rel_rmse < 0.015, "q4ku head softcap rel_rmse={rel_rmse:.5} too high");

    // Copy single row between q4ku buffers (shortlist dynamic slot update)
    let dst_q = q4ku::try_repack_slice(&gpu, &raw_u, k as u32, m as u32, None)?.expect("uniform u");
    let p_copy = q4ku::bind_copy_row(&gpu, &qw, &dst_q)?;
    let cp = q4ku::copy_row_params(k as u32, m as u32, m as u32, 77, 13);
    gpu.run_items(&[q4ku::copy_row_item(&p_copy, &cp, k as u32, true)], 1)?;

    let p_dst = q4ku::bind_matmul(&gpu, &dst_q, &codes_buf, &scales_buf, &out_buf, &out_buf, &frame_buf, k as u32, m as u32, q4ku::Epilogue::None)?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 1u32, 0, 0]))?;
    let qp1 = q4ku::quant_act_params(k as u32, 0, 0, max_n as u32);
    let mp1 = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None);
    gpu.run_items(
        &[
            q4ku::quant_act_item(&p_quant, &qp1, k as u32, 1, true),
            q4ku::matmul_item(&p_dst, &mp1, 1, k as u32, m as u32, false, true),
        ],
        1,
    )?;
    let mut got_c = vec![0f32; m];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got_c))?;
    assert!((got_c[13] - row0_m1[77]).abs() < 1e-4, "copied row mismatch: {} vs {}", got_c[13], row0_m1[77]);

    // Test OP 1 segmented mode (`f.flags == 1, m_src == 1`) + `force_op2` order invariance
    let mut seg_frame = vec![0u32; FRAME_WORDS as usize];
    seg_frame[1] = 20;
    seg_frame[2] = 1;
    seg_frame[3] = 2;
    seg_frame[8 + 2 * MAX_CHUNK as usize] = 3;
    seg_frame[8 + 2 * MAX_CHUNK as usize + 1] = 17;
    let seg_frame_buf = upload(&gpu, &seg_frame)?;
    let p_q_seg = q4ku::bind_quant_act(&gpu, &x_buf, &codes_buf, &scales_buf, &seg_frame_buf)?;
    let p_w_seg = q4ku::bind_matmul(&gpu, &qw, &codes_buf, &scales_buf, &out_buf, &out_buf, &seg_frame_buf, k as u32, m as u32, q4ku::Epilogue::None)?;
    let qp_s = q4ku::quant_act_seg_params(k as u32, 2, max_n as u32);
    let mp_s = q4ku::matmul_params(k as u32, m as u32, 0, 2, max_n as u32, q4ku::Epilogue::None);
    gpu.run_items(
        &[
            q4ku::quant_act_item(&p_q_seg, &qp_s, k as u32, 2, true),
            q4ku::matmul_item(&p_w_seg, &mp_s, 2, k as u32, m as u32, true, true),
        ],
        1,
    )?;
    let mut got_s = vec![0f32; 2 * m];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got_s))?;
    for (si, &src_t) in [3usize, 17].iter().enumerate() {
        for r in 0..m {
            let expected = unseg_n32[src_t * m + r];
            let got = got_s[si * m + r];
            assert!(
                (got - expected).abs() < 1e-5,
                "segmented q4ku mismatch on seg {si} (src_t={src_t}) row {r}: {got} vs {expected}"
            );
        }
    }

    // Test Q4KU_SPLITS == 1 path (`m = 8192, k = 256`) vs both FP32 ref and OP 3 (`N=64`)
    let (k1, m1) = (256usize, 8192usize);
    let raw_wide = make_uniform_q4_k_bytes(k1, m1, 41);
    let qw_wide = q4ku::try_repack_slice(&gpu, &raw_wide, k1 as u32, m1 as u32, None)?.expect("uniform wide");
    let x_wide = upload(&gpu, &inputs[..64 * k1])?;
    let c_wide = gpu.alloc((64 * k1) as u64)?;
    let s_wide = gpu.alloc(((k1 / 64) * 64 * 8) as u64)?;
    let o_wide16 = gpu.alloc((16 * m1 * 4) as u64)?;
    let o_wide64 = gpu.alloc((64 * m1 * 4) as u64)?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 16u32, 0, 0]))?;
    let pq_w = q4ku::bind_quant_act(&gpu, &x_wide, &c_wide, &s_wide, &frame_buf)?;
    let pm_w16 = q4ku::bind_matmul(&gpu, &qw_wide, &c_wide, &s_wide, &o_wide16, &o_wide16, &frame_buf, k1 as u32, m1 as u32, q4ku::Epilogue::None)?;
    let pm_w64 = q4ku::bind_matmul(&gpu, &qw_wide, &c_wide, &s_wide, &o_wide64, &o_wide64, &frame_buf, k1 as u32, m1 as u32, q4ku::Epilogue::None)?;
    let qpw16 = q4ku::quant_act_params(k1 as u32, 0, 0, 64);
    let mpw16 = q4ku::matmul_params(k1 as u32, m1 as u32, 0, 0, 64, q4ku::Epilogue::None);
    gpu.run_items(
        &[
            q4ku::quant_act_item(&pq_w, &qpw16, k1 as u32, 16, true),
            q4ku::matmul_item(&pm_w16, &mpw16, 16, k1 as u32, m1 as u32, true, true),
        ],
        1,
    )?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 64u32, 0, 0]))?;
    gpu.run_items(
        &[
            q4ku::quant_act_item(&pq_w, &qpw16, k1 as u32, 64, true),
            q4ku::matmul_item(&pm_w64, &mpw16, 64, k1 as u32, m1 as u32, false, true),
        ],
        1,
    )?;
    let mut got_w16 = vec![0f32; 16 * m1];
    let mut got_w64 = vec![0f32; 16 * m1];
    gpu.read_buf(&o_wide16, bytemuck::cast_slice_mut(&mut got_w16))?;
    gpu.read_buf(&o_wide64, bytemuck::cast_slice_mut(&mut got_w64))?;
    let mut max_w_drift = 0.0f32;
    for (a, b) in got_w16.iter().zip(&got_w64) {
        max_w_drift = max_w_drift.max((a - b).abs());
    }
    assert!(max_w_drift < 1e-5, "q4ku SPLITS=1 vs OP3 drift {max_w_drift} exceeds 1e-5");
    let mut row_ref = vec![0f32; k1];
    let mut esq = 0.0f64;
    let mut rsq = 0.0f64;
    for r in (0..m1).step_by(37) {
        quant::dequant_row(fmt, &raw_wide[r * 144..(r + 1) * 144], &mut row_ref);
        let expected: f32 = row_ref.iter().zip(&inputs[7 * k1..8 * k1]).map(|(a, b)| a * b).sum();
        let d = (got_w16[7 * m1 + r] - expected) as f64;
        esq += d * d;
        rsq += (expected as f64) * (expected as f64);
    }
    let rel_w = (esq / rsq.max(1e-12)).sqrt();
    assert!(rel_w < 0.03, "q4ku SPLITS=1 wide M=8192 rel_rmse={rel_w:.5} too high");
    Ok(())
}

#[test]
fn q4ku_fused_ffn_op6_matches_unfused() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !q4ku::q4ku_enabled(&gpu) {
        return Ok(());
    }
    let (k, m, max_n) = (512usize, 384usize, 128usize);
    let raw_g = make_uniform_q4_k_bytes(k, m, 7);
    let raw_u = make_uniform_q4_k_bytes(k, m, 19);
    let wg = q4ku::try_repack_slice(&gpu, &raw_g, k as u32, m as u32, None)?.expect("uniform gate");
    let wu = q4ku::try_repack_slice(&gpu, &raw_u, k as u32, m as u32, None)?.expect("uniform up");
    let inputs: Vec<f32> = (0..max_n * k)
        .map(|i| (((((i as u32).wrapping_mul(2654435761u32)) >> 24) as f32) - 128.0) * 0.015)
        .collect();
    let x_buf = upload(&gpu, &inputs)?;
    let in_codes = gpu.alloc((max_n * k) as u64)?;
    let in_scales = gpu.alloc(((k / 64) * max_n * 8) as u64)?;
    let a_fp32 = gpu.alloc((max_n * m * 4) as u64)?;
    let ref_codes = gpu.alloc((max_n * m) as u64)?;
    let ref_scales = gpu.alloc(((m / 64) * max_n * 8) as u64)?;
    let got_codes = gpu.alloc((max_n * m) as u64)?;
    let got_scales = gpu.alloc(((m / 64) * max_n * 8) as u64)?;
    let frame = gpu.alloc(16)?;

    let p_qin = q4ku::bind_quant_act(&gpu, &x_buf, &in_codes, &in_scales, &frame)?;
    let p_gate = q4ku::bind_matmul(&gpu, &wg, &in_codes, &in_scales, &a_fp32, &a_fp32, &frame, k as u32, m as u32, q4ku::Epilogue::None)?;
    let p_up = q4ku::bind_matmul(&gpu, &wu, &in_codes, &in_scales, &a_fp32, &a_fp32, &frame, k as u32, m as u32, q4ku::Epilogue::SwiGluInPlace)?;
    let p_qa = q4ku::bind_quant_act(&gpu, &a_fp32, &ref_codes, &ref_scales, &frame)?;
    let [p_fused_dec, p_fused_pre] = q4ku::bind_fused_ffn_gate_up_quant(&gpu, &wg, &wu, &in_codes, &in_scales, &got_codes, &got_scales, &frame)?;

    for &(n, m_out) in &[
        (1usize, m),
        (16, m),
        (17, m),
        (32, m),
        (40, m),
        (48, m),
        (64, m),
        (64, 256),
        (70, m),
        (96, m),
        (100, 256),
        (115, m),
    ] {
        gpu.write_buf(&frame, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
        let qp_in = q4ku::quant_act_params(k as u32, 0, 0, max_n as u32);
        let use_prefill_ref = m_out != m;
        let gp = if use_prefill_ref {
            q4ku::matmul_params_sliced(k as u32, m as u32, k as u32, m_out as u32, max_n as u32, q4ku::Epilogue::None)
        } else {
            q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None)
        };
        let up = if use_prefill_ref {
            q4ku::matmul_params_sliced(k as u32, m as u32, k as u32, m_out as u32, max_n as u32, q4ku::Epilogue::SwiGluInPlace)
        } else {
            q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::SwiGluInPlace)
        };
        let qp_a = q4ku::quant_act_params(m_out as u32, 0, 0, max_n as u32);
        let fp = q4ku::fused_ffn_params(k as u32, m as u32, m_out as u32, max_n as u32);
        let gate_item = if use_prefill_ref {
            q4ku::matmul_item_prefill(&p_gate, &gp, n as u32, m_out as u32, true)
        } else {
            q4ku::matmul_item(&p_gate, &gp, n as u32, k as u32, m_out as u32, false, true)
        };
        let up_item = if use_prefill_ref {
            q4ku::matmul_item_prefill(&p_up, &up, n as u32, m_out as u32, true)
        } else {
            q4ku::matmul_item(&p_up, &up, n as u32, k as u32, m_out as u32, false, true)
        };
        gpu.run_items(
            &[
                q4ku::quant_act_item(&p_qin, &qp_in, k as u32, n as u32, true),
                gate_item,
                up_item,
                q4ku::quant_act_item(&p_qa, &qp_a, m_out as u32, n as u32, true),
                q4ku::fused_ffn_item(&p_fused_dec, &p_fused_pre, &fp, n as u32, m_out as u32, true),
            ],
            1,
        )?;
        let mut rc = vec![0i8; n * m_out];
        let mut gc = vec![0i8; n * m_out];
        gpu.read_buf(&ref_codes, bytemuck::cast_slice_mut(&mut rc))?;
        gpu.read_buf(&got_codes, bytemuck::cast_slice_mut(&mut gc))?;
        let mut max_code_diff = 0i32;
        for (&a, &b) in rc.iter().zip(&gc) {
            max_code_diff = max_code_diff.max((a as i32 - b as i32).abs());
        }
        assert!(max_code_diff <= 1, "Q4KU_OP==6 (n={n}, m_out={m_out}) code diff {max_code_diff}");
        let mut rs = vec![0f32; (m_out / 64) * max_n * 2];
        let mut gs = vec![0f32; (m_out / 64) * max_n * 2];
        gpu.read_buf(&ref_scales, bytemuck::cast_slice_mut(&mut rs))?;
        gpu.read_buf(&got_scales, bytemuck::cast_slice_mut(&mut gs))?;
        let mut max_s_diff = 0.0f32;
        for g in 0..(m_out / 64) {
            for r in 0..n {
                let idx = (g * max_n + r) * 2;
                max_s_diff = max_s_diff.max((rs[idx] - gs[idx]).abs());
                max_s_diff = max_s_diff.max((rs[idx + 1] - gs[idx + 1]).abs());
            }
        }
        assert!(max_s_diff < 1e-4, "Q4KU_OP==6 (n={n}, m_out={m_out}) scale diff {max_s_diff}");
    }
    Ok(())
}

#[test]
fn q4ku_fused_qkvg_matches_separate() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !q4ku::q4ku_enabled(&gpu) {
        return Ok(());
    }
    let make_u_q4k = |rows: usize, k: usize, seed: u32| -> Vec<u8> {
        let nb = k / 256;
        let mut raw = vec![0u8; rows * nb * 144];
        for r in 0..rows {
            for b in 0..nb {
                let blk = &mut raw[(r * nb + b) * 144..(r * nb + b + 1) * 144];
                let d = f16::from_f32(0.01 + (((r + b + seed as usize) % 7) as f32) * 0.005);
                let dm = f16::from_f32(0.005 + (((r * 3 + b + seed as usize) % 5) as f32) * 0.003);
                blk[..2].copy_from_slice(&d.to_bits().to_le_bytes());
                blk[2..4].copy_from_slice(&dm.to_bits().to_le_bytes());
                let sc = ((r + b + seed as usize) % 60 + 1) as u8;
                let mn = ((r * 2 + b + seed as usize) % 60) as u8;
                for j in 0..4 {
                    blk[4 + j] = sc | ((sc >> 4) << 6);
                    blk[8 + j] = mn | ((mn >> 4) << 6);
                    blk[12 + j] = (sc & 15) | ((mn & 15) << 4);
                }
                for j in 0..128 {
                    let lo = ((r * 7 + b * 13 + j * 5 + seed as usize) & 15) as u8;
                    let hi = ((r * 11 + b * 3 + j * 9 + seed as usize) & 15) as u8;
                    blk[16 + j] = lo | (hi << 4);
                }
            }
        }
        raw
    };
    // Cover both split-K (total_m=640 < 8192) and unsplit (total_m=8704 >= 8192) decode + prefill.
    for &(k, qd, kd) in &[(512usize, 256usize, 64usize), (256, 4096, 256)] {
        let rq = make_u_q4k(qd, k, 1);
        let rk = make_u_q4k(kd, k, 2);
        let rv = make_u_q4k(kd, k, 3);
        let rg = make_u_q4k(qd, k, 4);
        let wq = q4ku::try_repack_slice(&gpu, &rq, k as u32, qd as u32, None)?.expect("wq");
        let wk = q4ku::try_repack_slice(&gpu, &rk, k as u32, kd as u32, None)?.expect("wk");
        let wv = q4ku::try_repack_slice(&gpu, &rv, k as u32, kd as u32, None)?.expect("wv");
        let wg = q4ku::try_repack_slice(&gpu, &rg, k as u32, qd as u32, None)?.expect("wg");
        // Exercise multi-stripe staging, unaligned k, and GPU-detected interior non-uniform block.
        let small_stage = gpu.alloc((64 * (k / 256) * 144) as u64)?;
        let w_fused = q4ku::try_repack_concat(
            &gpu,
            &[(&rq, qd as u32), (&rk, kd as u32), (&rv, kd as u32), (&rg, qd as u32)],
            k as u32,
            Some(&small_stage),
        )?
        .expect("fused qkvg");
        assert!(q4ku::try_repack_concat(&gpu, &[(&rq, qd as u32)], 0, None)?.is_none());
        let mut bad_rk = rk.clone();
        let bad_blk = (5usize).min((kd * (k / 256)) - 1);
        bad_rk[bad_blk * 144 + 4] ^= 7;
        assert!(
            q4ku::try_repack_concat(
                &gpu,
                &[(&rq, qd as u32), (&bad_rk, kd as u32)],
                k as u32,
                Some(&small_stage),
            )?
            .is_none(),
            "try_repack_concat must reject non-uniform interior block"
        );

        let storage_rows = 128u32;
        let max_n = 100usize;
        let x_buf = gpu.alloc((max_n * k * 4) as u64)?;
        let codes = gpu.alloc((max_n * k) as u64)?;
        let scales = gpu.alloc(((k / 64) * storage_rows as usize * 8) as u64)?;
        let q_ref = gpu.alloc((max_n * qd * 4) as u64)?;
        let k_ref = gpu.alloc((max_n * kd * 4) as u64)?;
        let v_ref = gpu.alloc((max_n * kd * 4) as u64)?;
        let g_ref = gpu.alloc((max_n * qd * 4) as u64)?;
        let q_got = gpu.alloc((max_n * qd * 4) as u64)?;
        let k_got = gpu.alloc((max_n * kd * 4) as u64)?;
        let v_got = gpu.alloc((max_n * kd * 4) as u64)?;
        let g_got = gpu.alloc((max_n * qd * 4) as u64)?;
        let frame = gpu.alloc(16)?;

        let p_qa = q4ku::bind_quant_act(&gpu, &x_buf, &codes, &scales, &frame)?;
        let pq = q4ku::bind_matmul(&gpu, &wq, &codes, &scales, &q_ref, &q_ref, &frame, k as u32, qd as u32, q4ku::Epilogue::None)?;
        let pk = q4ku::bind_matmul(&gpu, &wk, &codes, &scales, &k_ref, &k_ref, &frame, k as u32, kd as u32, q4ku::Epilogue::None)?;
        let pv = q4ku::bind_matmul(&gpu, &wv, &codes, &scales, &v_ref, &v_ref, &frame, k as u32, kd as u32, q4ku::Epilogue::None)?;
        let pg = q4ku::bind_matmul(&gpu, &wg, &codes, &scales, &g_ref, &g_ref, &frame, k as u32, qd as u32, q4ku::Epilogue::None)?;
        let total_m = (2 * qd + 2 * kd) as u32;
        let pf = q4ku::bind_matmul_qkvg(
            &gpu, &w_fused, &codes, &scales, &q_got, &k_got, &v_got, &g_got, &frame, k as u32, total_m,
        )?;
        let qa_p = q4ku::quant_act_params(k as u32, 0, 0, storage_rows);
        let mq = q4ku::matmul_params(k as u32, qd as u32, 0, 0, storage_rows, q4ku::Epilogue::None);
        let mk = q4ku::matmul_params(k as u32, kd as u32, 0, 0, storage_rows, q4ku::Epilogue::None);
        let mf = q4ku::qkvg_params(k as u32, qd as u32, kd as u32, storage_rows);

        for &(n, force_op2) in &[
            (1usize, false),
            (16, false),
            (32, false),
            (40, true),
            (48, false),
            (70, false),
            (85, false),
            (100, false),
        ] {
            let x_in: Vec<f32> = (0..n * k)
                .map(|i| (((i as u32).wrapping_mul(2654435761) >> 24) as f32 - 128.0) * 0.01)
                .collect();
            gpu.write_buf(&x_buf, bytemuck::cast_slice(&x_in))?;
            gpu.write_buf(&frame, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
            let items = [
                q4ku::quant_act_item(&p_qa, &qa_p, k as u32, n as u32, true),
                q4ku::matmul_item(&pq, &mq, n as u32, k as u32, qd as u32, force_op2, true),
                q4ku::matmul_item(&pk, &mk, n as u32, k as u32, kd as u32, force_op2, false),
                q4ku::matmul_item(&pv, &mk, n as u32, k as u32, kd as u32, force_op2, false),
                q4ku::matmul_item(&pg, &mq, n as u32, k as u32, qd as u32, force_op2, false),
                q4ku::matmul_item(&pf, &mf, n as u32, k as u32, total_m, force_op2, true),
            ];
            gpu.run_items(&items, 1)?;
            for (label, r_buf, g_buf, dim) in [
                ("Q", &q_ref, &q_got, qd),
                ("K", &k_ref, &k_got, kd),
                ("V", &v_ref, &v_got, kd),
                ("Gate", &g_ref, &g_got, qd),
            ] {
                let mut ref_v = vec![0f32; n * dim];
                let mut got_v = vec![0f32; n * dim];
                gpu.read_buf(r_buf, bytemuck::cast_slice_mut(&mut ref_v))?;
                gpu.read_buf(g_buf, bytemuck::cast_slice_mut(&mut got_v))?;
                let max_d = ref_v.iter().zip(&got_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_d < 1e-4, "fused qkvg {label} k={k} qd={qd} kd={kd} n={n}: max_diff={max_d}");
            }
        }
    }
    Ok(())
}

#[test]
fn glimmer_op24_fused_norm_quant_matches_unfused() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !q4ku::q4ku_enabled(&gpu) {
        return Ok(());
    }
    for &(h, n, write_norm, tap_en) in &[
        (512usize, 1usize, false, 0u32),
        (6656, 16, false, 1),
        (6656, 33, true, 1),
        (8192, 4, true, 1),
        (8256, 4, true, 1),
        (8704, 8, true, 1),
    ] {
        let storage_rows = 64u32;
        let proj_v: Vec<f32> = (0..n * h).map(|i| (((i * 37) % 97) as f32 - 48.0) * 0.02).collect();
        let x_init: Vec<f32> = (0..n * h).map(|i| (((i * 53) % 89) as f32 - 44.0) * 0.03).collect();
        let wp_v: Vec<f32> = (0..h).map(|i| 0.8 + ((i % 19) as f32) * 0.02).collect();
        let wn_v: Vec<f32> = (0..h).map(|i| 0.7 + ((i % 23) as f32) * 0.025).collect();

        let proj_b = upload(&gpu, &proj_v)?;
        let wp_b = upload(&gpu, &wp_v)?;
        let wn_b = upload(&gpu, &wn_v)?;
        let x_ref = upload(&gpu, &x_init)?;
        let x_got = upload(&gpu, &x_init)?;
        let norm_ref = gpu.alloc((n * h * 4) as u64)?;
        let norm_got = gpu.alloc((n * h * 4) as u64)?;
        let tap_ref = gpu.alloc((n * 5 * h * 4) as u64)?;
        let tap_got = gpu.alloc((n * 5 * h * 4) as u64)?;
        let rc = gpu.alloc((n * h) as u64)?;
        let rs = gpu.alloc(((h / 64) * storage_rows as usize * 8) as u64)?;
        let gc = gpu.alloc((n * h) as u64)?;
        let gs = gpu.alloc(((h / 64) * storage_rows as usize * 8) as u64)?;
        let frame = gpu.alloc(16)?;
        gpu.write_buf(&frame, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;

        let p14 = pipeline(&gpu, 14, 0, &[&proj_b, &wp_b, &x_ref, &wn_b, &norm_ref, &tap_ref, &frame])?;
        let p_qa = q4ku::bind_quant_act(&gpu, &norm_ref, &rc, &rs, &frame)?;
        let p24 = pipeline(&gpu, 24, 0, &[&proj_b, &wp_b, &x_got, &wn_b, &norm_got, &tap_got, &gc, &gs, &frame])?;
        let eps_post = 1e-8f32;
        let eps_next = 1e-5f32;
        let tap_idx = 2u32;
        let par14 = [h as u32, tap_en, tap_idx, 0, eps_post.to_bits(), eps_next.to_bits(), 0, 0];
        let par24 = [h as u32, tap_en, tap_idx, (storage_rows << 1) | u32::from(write_norm), eps_post.to_bits(), eps_next.to_bits(), 0, 0];
        let qp = q4ku::quant_act_params(h as u32, 0, 0, storage_rows);

        gpu.run_items(
            &[
                Item::Dispatch2(&p14, bytemuck::cast_slice(&par14), n as u32, 1, true),
                q4ku::quant_act_item(&p_qa, &qp, h as u32, n as u32, true),
                Item::Dispatch2(&p24, bytemuck::cast_slice(&par24), n as u32, 1, true),
            ],
            1,
        )?;
        let mut xr = vec![0f32; n * h];
        let mut xg = vec![0f32; n * h];
        gpu.read_buf(&x_ref, bytemuck::cast_slice_mut(&mut xr))?;
        gpu.read_buf(&x_got, bytemuck::cast_slice_mut(&mut xg))?;
        let x_diff = xr.iter().zip(&xg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(x_diff < 1e-5, "OP 24 x diff {x_diff} (h={h}, n={n})");

        if write_norm {
            let mut nr = vec![0f32; n * h];
            let mut ng = vec![0f32; n * h];
            gpu.read_buf(&norm_ref, bytemuck::cast_slice_mut(&mut nr))?;
            gpu.read_buf(&norm_got, bytemuck::cast_slice_mut(&mut ng))?;
            let n_diff = nr.iter().zip(&ng).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(n_diff < 1e-5, "OP 24 norm diff {n_diff} (h={h}, n={n})");
        }
        if tap_en != 0 {
            let mut tr = vec![0f32; n * 5 * h];
            let mut tg = vec![0f32; n * 5 * h];
            gpu.read_buf(&tap_ref, bytemuck::cast_slice_mut(&mut tr))?;
            gpu.read_buf(&tap_got, bytemuck::cast_slice_mut(&mut tg))?;
            let t_diff = tr.iter().zip(&tg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(t_diff < 1e-5, "OP 24 tap diff {t_diff} (h={h}, n={n})");
        }
        let mut c_r = vec![0i8; n * h];
        let mut c_g = vec![0i8; n * h];
        gpu.read_buf(&rc, bytemuck::cast_slice_mut(&mut c_r))?;
        gpu.read_buf(&gc, bytemuck::cast_slice_mut(&mut c_g))?;
        let c_diff = c_r.iter().zip(&c_g).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(c_diff <= 1, "OP 24 codes diff {c_diff} (h={h}, n={n})");

        let mut s_r = vec![0f32; (h / 64) * storage_rows as usize * 2];
        let mut s_g = vec![0f32; (h / 64) * storage_rows as usize * 2];
        gpu.read_buf(&rs, bytemuck::cast_slice_mut(&mut s_r))?;
        gpu.read_buf(&gs, bytemuck::cast_slice_mut(&mut s_g))?;
        let mut s_diff = 0.0f32;
        for g in 0..(h / 64) {
            for r in 0..n {
                let idx = (g * storage_rows as usize + r) * 2;
                s_diff = s_diff.max((s_r[idx] - s_g[idx]).abs());
                s_diff = s_diff.max((s_r[idx + 1] - s_g[idx + 1]).abs());
            }
        }
        assert!(s_diff < 1e-4, "OP 24 scales diff {s_diff} (h={h}, n={n})");
    }
    Ok(())
}

#[test]
#[ignore = "Apple10 NAX q4ku microbenchmark; run on an idle Mac"]
fn q4ku_projection_bench() -> Result<()> {
    let gpu = Gpu::new()?;
    anyhow::ensure!(gpu.has_metal4() && gpu.has_nax(), "requires Metal 4 + Apple10 NAX");
    let max_n = 1024usize;
    for (k, m) in [(6656usize, 19968usize), (19968, 6656)] {
        let raw = make_uniform_q4_k_bytes(k, m, 3);
        let qw = q4ku::try_repack_slice(&gpu, &raw, k as u32, m as u32, None)?.expect("uniform");
        let x = upload(&gpu, &vec![0.25f32; max_n * k])?;
        let codes = gpu.alloc((max_n * k) as u64)?;
        let scales = gpu.alloc(((k / 64) * max_n * 8) as u64)?;
        let out = gpu.alloc((max_n * m * 4) as u64)?;
        let frame = gpu.alloc(16)?;
        let p_quant = q4ku::bind_quant_act(&gpu, &x, &codes, &scales, &frame)?;
        let p_mat = q4ku::bind_matmul(&gpu, &qw, &codes, &scales, &out, &out, &frame, k as u32, m as u32, q4ku::Epilogue::None)?;
        let raw_bytes = (k / 256) * 144 * m;
        for &n in &[1usize, 8, 16, 32, 64, 256, 512, 1024] {
            gpu.write_buf(&frame, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
            let qp = q4ku::quant_act_params(k as u32, 0, 0, max_n as u32);
            let mp = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None);
            let mut items = Vec::new();
            for _ in 0..5 {
                items.push(q4ku::quant_act_item(&p_quant, &qp, k as u32, n as u32, true));
                items.push(q4ku::matmul_item(&p_mat, &mp, n as u32, k as u32, m as u32, false, true));
            }
            let rec = gpu.record_items(&items)?;
            for _ in 0..3 { gpu.submit_recorded(&rec)?; }
            let mut times = [0.0f64; 7];
            for t in &mut times {
                let s = Instant::now();
                gpu.submit_recorded(&rec)?;
                *t = s.elapsed().as_secs_f64() / 5.0;
            }
            times.sort_by(f64::total_cmp);
            let s = times[times.len() / 2];
            let tops = (2.0 * (k as f64) * (m as f64) * (n as f64)) / s * 1e-12;
            eprintln!(
                "q4ku NAX K={k:5} M={m:5} N={n:4}: {:7.3} ms  {:6.1} GB/s  {:5.2} TOPS",
                s * 1e3,
                (raw_bytes as f64) / s * 1e-9,
                tops
            );
        }
    }
    Ok(())
}

#[test]
fn compact_tree_kv_op19_matches_ring_wrap() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    // Test FP16 target (256 u32/row), Q8 target (136 u32/row), and FP16 draft (1024 u32/row)
    for &(ring, row_words, start) in &[(12usize, 256usize, 9usize), (16, 136, 13), (20, 1024, 17)] {
        let init: Vec<u32> = (0..ring)
            .flat_map(|slot| (0..row_words).map(move |w| ((slot as u32) << 16) | (w as u32)))
            .collect();
        let buf = upload(&gpu, &init)?;
        let pipe = pipeline_with_kv(&gpu, 19, 0, &[&buf, &frame_buf], false)?;

        // Non-identity path straddling wrap boundary with adjacent overlaps (path[r] >= r)
        let path = [0usize, 1, 3, 4, 7, 9];
        let mut frame = [0u32; 8 + MAX_TREE_NODES];
        frame[0] = start as u32;
        frame[1] = path.len() as u32;
        for (r, &src) in path.iter().enumerate() {
            frame[8 + r] = src as u32;
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&frame[..8 + path.len()]))?;
        let params = [row_words as u32, 0, ring as u32, 0, 0, 0, 0, 0];
        let item = Item::Dispatch2(
            &pipe,
            bytemuck::cast_slice(&params),
            (row_words as u32).div_ceil(256),
            1,
            false,
        );
        gpu.run_items(&[item], 1)?;

        let mut got = vec![0u32; ring * row_words];
        gpu.read_buf(&buf, bytemuck::cast_slice_mut(&mut got))?;
        for (r, &src) in path.iter().enumerate() {
            let dst_slot = (start + r) % ring;
            let orig_slot = (start + src) % ring;
            let expected: Vec<u32> = (0..row_words)
                .map(|w| ((orig_slot as u32) << 16) | (w as u32))
                .collect();
            assert_eq!(
                &got[dst_slot * row_words..(dst_slot + 1) * row_words],
                expected.as_slice(),
                "OP 19 ring={ring} words={row_words} r={r} (phys {dst_slot}) != src={src} (phys {orig_slot})"
            );
        }
    }
    Ok(())
}

#[test]
fn gpu_top64_sampler_matches_cpu_sample_exact() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let vocab = 202048usize;
    let n = 4usize;
    let shards = (vocab as u32).div_ceil(4096);
    let mut logits = vec![-12.0f32; n * vocab];
    for row in 0..n {
        let base = row * vocab;
        for i in 0..vocab {
            logits[base + i] = -8.0 + (((i * 73 + row * 191) % 997) as f32) * 0.01;
        }
        // Inject sharp peaks across distinct shards, exact ties across shards, NaN, and Inf
        logits[base + 11] = 15.0;
        logits[base + 4096 + 11] = 15.0; // exact tie across shard boundary -> id 11 must precede 4107
        logits[base + vocab - 1] = 14.5; // last partial shard
        logits[base + 8192 + 5] = f32::NAN;
        logits[base + 8192 + 6] = f32::INFINITY;
        logits[base + 8192 + 7] = f32::NEG_INFINITY;
        // Inject 80 high values in shard 3 to stress intra-shard top-64 extraction
        for j in 0..80 {
            logits[base + 3 * 4096 + j * 13] = 8.0 + (j as f32) * 0.08;
        }
    }
    let logits_buf = upload(&gpu, &logits)?;
    let partials_buf = gpu.alloc((n as u64) * u64::from(shards) * 64 * 8)?;
    let out_buf = gpu.alloc((n as u64) * 64 * 8)?;
    let frame_buf = upload(&gpu, &[0u32, n as u32, 0, 0])?;

    for (scale, cap) in [(1.0f32, 0.0f32), (0.5f32, 20.0f32)] {
        let p22 = pipeline(&gpu, 22, 0, &[&logits_buf, &partials_buf, &frame_buf])?;
        let p23 = pipeline(&gpu, 23, 0, &[&partials_buf, &out_buf, &frame_buf])?;
        let pr22 = [vocab as u32, 0, 0, 0, 0, 0, scale.to_bits(), cap.to_bits()];
        let pr23 = [shards, 0, 0, 0, 0, 0, 0, 0];
        let items = [
            Item::Dispatch2(&p22, bytemuck::cast_slice(&pr22), shards, n as u32, true),
            Item::Dispatch2(&p23, bytemuck::cast_slice(&pr23), 1, n as u32, true),
        ];
        gpu.run_items(&items, 1)?;
        let mut top64 = vec![dflash::TopPair::default(); n * 64];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut top64))?;

        let cfgs = [
            SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.7, top_k: 16, top_p: 0.90, min_p: 0.05, presence_penalty: 0.0 },
        ];
        for row in 0..n {
            let mut cpu_row = logits[row * vocab..(row + 1) * vocab].to_vec();
            if scale != 1.0 || cap > 0.0 {
                for x in &mut cpu_row {
                    if x.is_finite() {
                        let mut v = *x * scale;
                        if cap > 0.0 {
                            v = cap * (v / cap).clamp(-10.0, 10.0).tanh();
                        }
                        *x = v;
                    }
                }
            }
            let gpu_pairs: Vec<(f32, u32)> = top64[row * 64..(row + 1) * 64]
                .iter()
                .map(|tp| (tp.val, tp.id))
                .collect();
            // Verify tie order across shards: 11 before 4107
            assert_eq!(gpu_pairs[0].1, 11);
            assert_eq!(gpu_pairs[1].1, 4107);
            assert_eq!(gpu_pairs[2].1, (vocab - 1) as u32);
            for cfg in &cfgs {
                let mut rng_cpu = Rng::new(777 + row as u64);
                let mut rng_gpu = Rng::new(777 + row as u64);
                for _ in 0..32 {
                    let tc = sample::sample(&cpu_row, cfg, &mut rng_cpu);
                    let tg = sample::sample_from_top_k(&gpu_pairs, cfg, &mut rng_gpu);
                    assert_eq!(tc, tg, "GPU top64 vs CPU sample mismatch (scale={scale} cap={cap} row={row} cfg={cfg:?})");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn bf16_nax_matches_fp32_across_draft_shapes() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !gpu.has_metal4() || !gpu.has_nax() {
        return Ok(());
    }
    for (k, m) in [(512usize, 256usize), (1024, 320)] {
        let max_n = 32usize;
        let w_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37) % 1009) as f32 - 504.0) * 0.002)
            .collect();
        let w_bf16: Vec<u16> = w_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let x_f32: Vec<f32> = (0..max_n * k)
            .map(|i| (i as f32 * 0.23).sin() + 0.25 * (i as f32 * 0.07).cos())
            .collect();

        let w_buf = upload(&gpu, &w_bf16)?;
        let x_buf = upload(&gpu, &x_f32)?;
        let out_buf = gpu.alloc((max_n * m * 4) as u64)?;
        let frame_buf = gpu.alloc(16)?;
        let [p16, p32] = q4ku::bind_bf16_matmul(&gpu, &w_buf, &x_buf, &out_buf, &frame_buf)?;

        for &n in &[1usize, 8, 16, 25, 32] {
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]))?;
            let params = q4ku::matmul_params(k as u32, m as u32, 0, 0, max_n as u32, q4ku::Epilogue::None);
            let item = q4ku::bf16_matmul_item(&p16, &p32, &params, n as u32, m as u32, true);
            gpu.run_items(&[item], 1)?;
            let mut got = vec![0f32; n * m];
            gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;

            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for t in 0..n {
                for r in 0..m {
                    let expected: f32 = w_bf16[r * k..(r + 1) * k]
                        .iter()
                        .zip(&x_f32[t * k..(t + 1) * k])
                        .map(|(&wb, &xv)| half::bf16::from_bits(wb).to_f32() * xv)
                        .sum();
                    let d = (got[t * m + r] - expected) as f64;
                    err_sq += d * d;
                    ref_sq += (expected as f64) * (expected as f64);
                }
            }
            let rel_rmse = (err_sq / ref_sq.max(1e-12)).sqrt();
            assert!(rel_rmse < 0.005, "bf16 NAX K={k} M={m} N={n} rel_rmse={rel_rmse:.6} too high");
        }
    }
    Ok(())
}

#[test]
fn attn_nax_matches_op3_across_all_modes() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }

    // 1. Target GQA-16 (32Q / 2KV, D=128): FP16 & Q8_0 KV, SWA ring wrap & Global window=0,
    //    N=1 (short & split-KV long), N=5/8/16/32 (causal & tree flags=2), N=40/130 (prefill).
    let (heads, kv) = (32usize, 2usize);
    let max_n = 130usize;
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;

    for &(ring, window, pos0) in &[
        (160usize, 48usize, 180usize),
        (400usize, 0usize, 220usize),
        (3072usize, 2048usize, 2060usize),
    ] {
        let is_local = window != 0;
        let total = pos0 + max_n;
        let mut k_all = vec![0f32; total * kv * 128];
        let mut v_all = vec![0f32; total * kv * 128];
        for t in 0..total {
            for h in 0..kv {
                for d in 0..128 {
                    k_all[(t * kv + h) * 128 + d] =
                        ((t * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * 1.8;
                    v_all[(t * kv + h) * 128 + d] =
                        ((t * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.4;
                }
            }
        }
        let mut q_all = vec![0f32; max_n * heads * 128];
        let mut gate_all = vec![0f32; max_n * heads * 128];
        for t in 0..max_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_all[(t * heads + h) * 128 + d] =
                        ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.3;
                    gate_all[(t * heads + h) * 128 + d] =
                        ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let out_ref = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];

        for kv_q8 in [false, true] {
            let cache_buf = if kv_q8 {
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
                            let kw_i = base + 32 + blk / 2;
                            let vw_i = base + 66 + blk / 2;
                            if blk % 2 == 0 {
                                raw[kw_i] = (raw[kw_i] & 0xffff_0000) | (kd.to_bits() as u32);
                                raw[vw_i] = (raw[vw_i] & 0xffff_0000) | (vd.to_bits() as u32);
                            } else {
                                raw[kw_i] = (raw[kw_i] & 0x0000_ffff) | ((kd.to_bits() as u32) << 16);
                                raw[vw_i] = (raw[vw_i] & 0x0000_ffff) | ((vd.to_bits() as u32) << 16);
                            }
                        }
                    }
                }
                upload(&gpu, &raw)?
            } else {
                let mut raw = vec![0u16; ring * kv * 256];
                for phys in (total.saturating_sub(ring))..total {
                    for h in 0..kv {
                        let base = ((phys % ring) * kv + h) * 256;
                        for d in 0..128 {
                            raw[base + d] = f16::from_f32(k_all[(phys * kv + h) * 128 + d]).to_bits();
                            raw[base + 128 + d] = f16::from_f32(v_all[(phys * kv + h) * 128 + d]).to_bits();
                        }
                    }
                }
                upload(&gpu, &raw)?
            };

            let p3 = pipeline_with_kv(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], kv_q8)?;
            let nax = attn_nax::TargetAttnNax::new(
                &gpu,
                &q_buf,
                &cache_buf,
                &gate_buf,
                &out_nax,
                &p_out,
                &p_stats,
                &frame_buf,
                kv_q8,
                false,
                is_local,
            )?;

            // Causal modes: N=1 short, N=1 split-KV, N=5 (partial TG), N=8, N=16, N=32, N=40, N=130
            for &(n, split_kv) in &[
                (1usize, false),
                (1, true),
                (5, false),
                (8, false),
                (16, false),
                (32, false),
                (40, false),
                (130, false),
            ] {
                // Skip if pos0 + n would overwrite needed slots in ring for SWA window
                if is_local && n > ring - window {
                    continue;
                }
                let mut fwords = vec![0u32; FRAME_WORDS as usize];
                fwords[0] = pos0 as u32;
                fwords[1] = n as u32;
                gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
                let mut items = vec![Item::Dispatch2(
                    &p3,
                    bytemuck::cast_slice(&params),
                    heads as u32,
                    n as u32,
                    true,
                )];
                nax.push_items(&params, n as u32, AttnMode::Causal, split_kv, true, &mut items);
                gpu.run_items(&items, 1)?;
                let mut r = vec![0f32; n * heads * 128];
                let mut g = vec![0f32; n * heads * 128];
                gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
                gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
                let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
                    "TargetAttnNax causal ring={ring} win={window} q8={kv_q8} n={n} split={split_kv}: max_err={max_err}"
                );
            }

            // Tree mode (flags=2): N=16 branching tree with unused slot & deep branch
            let parents: [i32; 16] = [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -2];
            let mut fwords = vec![0u32; FRAME_WORDS as usize];
            fwords[0] = pos0 as u32;
            fwords[1] = 16;
            fwords[2] = 2;
            let mut depths = [0u32; 16];
            let mut anc = [0u32; 16];
            anc[0] = 1;
            for r in 1..16usize {
                if parents[r] == -2 {
                    depths[r] = 1;
                    anc[r] = 1 | (1 << r);
                } else {
                    let pu = parents[r] as usize;
                    depths[r] = depths[pu] + 1;
                    anc[r] = anc[pu] | (1 << r);
                }
            }
            for r in 0..16usize {
                fwords[8 + r] = pos0 as u32 + depths[r];
                fwords[264 + r] = anc[r];
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
            let mut items = vec![Item::Dispatch2(
                &p3,
                bytemuck::cast_slice(&params),
                heads as u32,
                16,
                true,
            )];
            nax.push_items(&params, 16, AttnMode::Tree, false, true, &mut items);
            gpu.run_items(&items, 1)?;
            let mut r = vec![0f32; 16 * heads * 128];
            let mut g = vec![0f32; 16 * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
                "TargetAttnNax tree ring={ring} win={window} q8={kv_q8}: max_err={max_err}"
            );

            // Segmented mode (flags=1): 2 segments packed (3 + 5 = 8 tokens), FP16 KV
            if !kv_q8 {
                let mut fwords = vec![0u32; FRAME_WORDS as usize];
                fwords[0] = pos0 as u32;
                fwords[1] = 8;
                fwords[2] = 1;
                fwords[3] = 2;
                for i in 0..8usize {
                    let s0 = if i < 3 { 0 } else { 3 };
                    let loc = if i < 3 { i } else { i - 3 };
                    fwords[8 + i] = (pos0 + loc) as u32;
                    fwords[264 + i] = s0 as u32;
                }
                gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
                let mut items = vec![Item::Dispatch2(
                    &p3,
                    bytemuck::cast_slice(&params),
                    heads as u32,
                    8,
                    true,
                )];
                nax.push_items(&params, 8, AttnMode::Segmented, false, true, &mut items);
                gpu.run_items(&items, 1)?;
                let mut r = vec![0f32; 8 * heads * 128];
                let mut g = vec![0f32; 8 * heads * 128];
                gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
                gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
                let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
                    "TargetAttnNax segmented ring={ring} win={window}: max_err={max_err}"
                );
            }
        }
    }

    // 2. Draft GQA-4 (32Q / 8KV, non-causal p.scale=1.0, ungated, FP16 KV, SWA wrap)
    let (d_heads, d_kv, d_ring, d_win, d_pos0) = (32usize, 8usize, 80usize, 48usize, 90usize);
    let d_total = d_pos0 + 16;
    let mut d_cache = vec![0u16; d_ring * d_kv * 256];
    for phys in (d_total.saturating_sub(d_ring))..d_total {
        for h in 0..d_kv {
            let base = ((phys % d_ring) * d_kv + h) * 256;
            for d in 0..128 {
                let kv_v = ((phys * 17 + h * 29 + d * 3) as f32 * 0.11).sin() * 1.5;
                let vv_v = ((phys * 19 + h * 13 + d * 7) as f32 * 0.17).cos() * 1.3;
                d_cache[base + d] = f16::from_f32(kv_v).to_bits();
                d_cache[base + 128 + d] = f16::from_f32(vv_v).to_bits();
            }
        }
    }
    let d_q: Vec<f32> = (0..16 * d_heads * 128)
        .map(|i| ((i * 7 + 3) as f32 * 0.09).sin() * 1.2)
        .collect();
    let dq_buf = upload(&gpu, &d_q)?;
    let dc_buf = upload(&gpu, &d_cache)?;
    let dout_ref = gpu.alloc((16 * d_heads * 128 * 4) as u64)?;
    let dout_nax = gpu.alloc((16 * d_heads * 128 * 4) as u64)?;
    let dp_out = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 16 * (d_heads as u64) * 128 * 4)?;
    let dp_stats = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 16 * (d_heads as u64) * 8)?;
    let d_params = [d_heads as u32, d_kv as u32, d_ring as u32, d_win as u32, 0, 0, 1.0f32.to_bits(), 0];
    let dp3 = pipeline_with_kv(&gpu, 3, 0, &[&dq_buf, &dc_buf, &dq_buf, &dout_ref, &frame_buf], false)?;
    let dnax = attn_nax::DraftAttnNax::new(&gpu, &dq_buf, &dc_buf, &dout_nax, &dp_out, &dp_stats, &frame_buf)?;
    for n in [5usize, 8, 16] {
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = d_pos0 as u32;
        fwords[1] = n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(
            &dp3,
            bytemuck::cast_slice(&d_params),
            d_heads as u32,
            n as u32,
            true,
        )];
        dnax.push_items(&d_params, n as u32, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; n * d_heads * 128];
        let mut g = vec![0f32; n * d_heads * 128];
        gpu.read_buf(&dout_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&dout_nax, bytemuck::cast_slice_mut(&mut g))?;
        let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
            "DraftAttnNax n={n}: max_err={max_err}"
        );
    }
    Ok(())
}

#[test]
fn attn_nax_nan_poison_ring_edge_and_segmented_permutation() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let (heads, kv) = (32usize, 2usize);
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;

    // 1. NaN/Inf-poisoned unwritten tail slots + small/non-32-aligned rings + tree edge cases
    //    (ring < 32, ring % 32 != 0, tree ring wrap, f.pos == 0, n == 1 SPLITS=1 tree, deep window >= f.pos).
    for &(ring, window, pos0) in &[
        (64usize, 0usize, 0usize),    // f.pos == 0, tail slots [n..32) poisoned with NaN/Inf
        (24usize, 12usize, 20usize),  // ring < 32 + tree crosses ring
        (50usize, 3usize, 44usize),   // ring % 32 != 0 + tree crosses ring + deep branch begin >= f.pos
        (128usize, 0usize, 19usize),  // non-aligned pos0 with poisoned slots [19+n..128)
    ] {
        let max_n = 32usize;
        let q_all: Vec<f32> = (0..max_n * heads * 128)
            .map(|i| ((i * 11 + 5) as f32 * 0.13).sin())
            .collect();
        let gate_all: Vec<f32> = (0..max_n * heads * 128)
            .map(|i| ((i * 7 + 2) as f32 * 0.09).cos())
            .collect();
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let out_ref = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];

        // Fill ENTIRE cache with alternating NaN / +Inf first, then populate ONLY valid slots [start..pos0+n).
        let build_poisoned_cache = |n: usize| -> Result<Buf> {
            let mut raw = vec![0u16; ring * kv * 256];
            for (idx, cell) in raw.iter_mut().enumerate() {
                *cell = if idx % 2 == 0 { f16::NAN.to_bits() } else { f16::INFINITY.to_bits() };
            }
            let live_start = if window > 0 {
                (pos0 + 1).saturating_sub(window)
            } else {
                0
            };
            for phys in live_start..(pos0 + n) {
                for h in 0..kv {
                    let base = ((phys % ring) * kv + h) * 256;
                    for d in 0..128 {
                        let kv_v = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * 1.4;
                        let vv_v = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.2;
                        raw[base + d] = f16::from_f32(kv_v).to_bits();
                        raw[base + 128 + d] = f16::from_f32(vv_v).to_bits();
                    }
                }
            }
            upload(&gpu, &raw)
        };

        for &n in &[1usize, 5, 16] {
            if window > 0 && n > ring - window {
                continue;
            }
            if pos0 + n > ring && window == 0 {
                continue;
            }
            let cache_buf = build_poisoned_cache(n)?;
            let p3 = pipeline_with_kv(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], false)?;
            let nax = attn_nax::TargetAttnNax::new(
                &gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf, false, false, window != 0,
            )?;

            // Causal with poisoned tail slots
            let mut fwords = vec![0u32; FRAME_WORDS as usize];
            fwords[0] = pos0 as u32;
            fwords[1] = n as u32;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
            let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true)];
            nax.push_items(&params, n as u32, AttnMode::Causal, false, true, &mut items);
            gpu.run_items(&items, 1)?;
            let mut r = vec![0f32; n * heads * 128];
            let mut g = vec![0f32; n * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                g.iter().all(|v| v.is_finite()) && err < 3e-3,
                "poisoned causal ring={ring} win={window} pos0={pos0} n={n}: err={err}"
            );

            // Tree (flags=2) with poisoned tail slots (includes n=1 SPLITS=1 tree + deep chain)
            fwords[2] = 2;
            for i in 0..n {
                fwords[8 + i] = (pos0 + i) as u32;
                fwords[264 + i] = ((1u64 << (i + 1)) - 1) as u32;
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
            let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true)];
            nax.push_items(&params, n as u32, AttnMode::Tree, false, true, &mut items);
            gpu.run_items(&items, 1)?;
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                g.iter().all(|v| v.is_finite()) && err < 3e-3,
                "poisoned tree ring={ring} win={window} pos0={pos0} n={n}: err={err}"
            );
        }
    }

    // 2. Segmented permutation invariance (BAT == 0.0 bit-exact!) with two 34-token segments straddling ring.
    let (s_ring, s_win, s_pos) = (120usize, 48usize, 100usize);
    let seg_len = 34usize;
    let total_n = 2 * seg_len;
    let q_seg: Vec<f32> = (0..total_n * heads * 128)
        .map(|i| ((i * 13 + 7) as f32 * 0.11).sin())
        .collect();
    let gate_seg: Vec<f32> = (0..total_n * heads * 128)
        .map(|i| ((i * 5 + 3) as f32 * 0.07).cos())
        .collect();
    let mut cache_fwd = vec![0u16; s_ring * kv * 256];
    let mut cache_rev = vec![0u16; s_ring * kv * 256];
    for p in (s_pos + 1 - s_win)..s_pos {
        for h in 0..kv {
            let base = ((p % s_ring) * kv + h) * 256;
            for d in 0..128 {
                let kv_v = f16::from_f32(((p * 17 + h * 31 + d) as f32 * 0.13).sin()).to_bits();
                let vv_v = f16::from_f32(((p * 23 + h * 11 + d) as f32 * 0.17).cos()).to_bits();
                cache_fwd[base + d] = kv_v;
                cache_fwd[base + 128 + d] = vv_v;
                cache_rev[base + d] = kv_v;
                cache_rev[base + 128 + d] = vv_v;
            }
        }
    }
    // Segment A at [0..34) in fwd / [34..68) in rev; Segment B vice versa.
    for local in 0..seg_len {
        for h in 0..kv {
            for d in 0..128 {
                let ka = f16::from_f32(((local * 19 + h * 7 + d + 100) as f32 * 0.12).sin()).to_bits();
                let va = f16::from_f32(((local * 29 + h * 3 + d + 100) as f32 * 0.15).cos()).to_bits();
                let kb = f16::from_f32(((local * 37 + h * 5 + d + 200) as f32 * 0.14).sin()).to_bits();
                let vb = f16::from_f32(((local * 41 + h * 9 + d + 200) as f32 * 0.16).cos()).to_bits();
                let bf_a = (((s_pos + local) % s_ring) * kv + h) * 256;
                let bf_b = (((s_pos + seg_len + local) % s_ring) * kv + h) * 256;
                cache_fwd[bf_a + d] = ka; cache_fwd[bf_a + 128 + d] = va;
                cache_fwd[bf_b + d] = kb; cache_fwd[bf_b + 128 + d] = vb;
                cache_rev[bf_b + d] = ka; cache_rev[bf_b + 128 + d] = va;
                cache_rev[bf_a + d] = kb; cache_rev[bf_a + 128 + d] = vb;
            }
        }
    }
    let mut q_rev = vec![0f32; q_seg.len()];
    let mut gate_rev = vec![0f32; gate_seg.len()];
    let seg_floats = seg_len * heads * 128;
    q_rev[..seg_floats].copy_from_slice(&q_seg[seg_floats..]);
    q_rev[seg_floats..].copy_from_slice(&q_seg[..seg_floats]);
    gate_rev[..seg_floats].copy_from_slice(&gate_seg[seg_floats..]);
    gate_rev[seg_floats..].copy_from_slice(&gate_seg[..seg_floats]);

    let run_seg = |q_v: &[f32], g_v: &[f32], c_v: &[u16]| -> Result<Vec<f32>> {
        let qb = upload(&gpu, q_v)?;
        let gb = upload(&gpu, g_v)?;
        let cb = upload(&gpu, c_v)?;
        let ob = gpu.alloc((q_v.len() * 4) as u64)?;
        let nax = attn_nax::TargetAttnNax::new(
            &gpu, &qb, &cb, &gb, &ob, &p_out, &p_stats, &frame_buf, false, false, true,
        )?;
        let mut fw = vec![0u32; FRAME_WORDS as usize];
        fw[0] = s_pos as u32;
        fw[1] = total_n as u32;
        fw[2] = 1;
        fw[3] = 2;
        for i in 0..total_n {
            let s0 = if i < seg_len { 0 } else { seg_len };
            fw[8 + i] = (s_pos + (i - s0)) as u32;
            fw[264 + i] = s0 as u32;
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fw))?;
        let pr = [heads as u32, kv as u32, s_ring as u32, s_win as u32, 0, 0, 0, 0];
        let mut items = Vec::new();
        nax.push_items(&pr, total_n as u32, AttnMode::Segmented, false, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut out = vec![0f32; q_v.len()];
        gpu.read_buf(&ob, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    };
    let out_fwd = run_seg(&q_seg, &gate_seg, &cache_fwd)?;
    let out_rev = run_seg(&q_rev, &gate_rev, &cache_rev)?;
    assert_eq!(
        &out_fwd[..seg_floats],
        &out_rev[seg_floats..],
        "Segmented NAX permutation invariance (BAT == 0.0) violated for segment A across ring wrap"
    );
    assert_eq!(
        &out_fwd[seg_floats..],
        &out_rev[..seg_floats],
        "Segmented NAX permutation invariance (BAT == 0.0) violated for segment B across ring wrap"
    );

    // 3. Draft GQA-4 poisoned tail slots + pos0=0 + ring < 32 + n=1.
    let (d_heads, d_kv, d_ring, d_win) = (32usize, 8usize, 24usize, 12usize);
    let mut d_raw = vec![f16::NAN.to_bits(); d_ring * d_kv * 256];
    for phys in 0..5usize {
        for h in 0..d_kv {
            let base = ((phys % d_ring) * d_kv + h) * 256;
            for d in 0..128 {
                d_raw[base + d] = f16::from_f32(((phys * 11 + h * 7 + d) as f32 * 0.11).sin()).to_bits();
                d_raw[base + 128 + d] = f16::from_f32(((phys * 13 + h * 5 + d) as f32 * 0.17).cos()).to_bits();
            }
        }
    }
    let dq: Vec<f32> = (0..5 * d_heads * 128).map(|i| ((i * 7 + 1) as f32 * 0.09).sin()).collect();
    let dqb = upload(&gpu, &dq)?;
    let dcb = upload(&gpu, &d_raw)?;
    let dor = gpu.alloc((5 * d_heads * 128 * 4) as u64)?;
    let don = gpu.alloc((5 * d_heads * 128 * 4) as u64)?;
    let dpo = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 16 * (d_heads as u64) * 128 * 4)?;
    let dps = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 16 * (d_heads as u64) * 8)?;
    let dpr = [d_heads as u32, d_kv as u32, d_ring as u32, d_win as u32, 0, 0, 1.0f32.to_bits(), 0];
    let dp3 = pipeline_with_kv(&gpu, 3, 0, &[&dqb, &dcb, &dqb, &dor, &frame_buf], false)?;
    let dnax = attn_nax::DraftAttnNax::new(&gpu, &dqb, &dcb, &don, &dpo, &dps, &frame_buf)?;
    for n in [1usize, 5] {
        let mut fw = vec![0u32; FRAME_WORDS as usize];
        fw[0] = 0;
        fw[1] = n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fw))?;
        let mut items = vec![Item::Dispatch2(&dp3, bytemuck::cast_slice(&dpr), d_heads as u32, n as u32, true)];
        dnax.push_items(&dpr, n as u32, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; n * d_heads * 128];
        let mut g = vec![0f32; n * d_heads * 128];
        gpu.read_buf(&dor, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&don, bytemuck::cast_slice_mut(&mut g))?;
        let err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(g.iter().all(|v| v.is_finite()) && err < 3e-3, "Draft poisoned n={n}: err={err}");
    }
    Ok(())
}

#[test]
fn attn_nax_kv_paged_op0_and_op2_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let (heads, kv) = (32usize, 2usize);
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;

    // Exercise Global (window=0) and SWA (window=2048) with KV_PAGED=1, realistic spiky scores
    // that trigger lazy-reference softmax raises across multiple super-steps, plus determinism checks.
    for &(ring, window, pos0, max_n) in &[
        (2048usize, 0usize, 0usize, 1024usize),
        (2048usize, 0usize, 17usize, 261usize),
        (2048usize, 0usize, 128usize, 262usize),
        (2048usize, 0usize, 317usize, 263usize),
        (2048usize, 0usize, 1024usize, 16usize),
        (3072usize, 2048usize, 0usize, 1024usize),
        (3072usize, 2048usize, 2048usize, 16usize),
        (3072usize, 2048usize, 2060usize, 130usize),
        (3072usize, 2048usize, 2060usize, 300usize),
    ] {
        let is_local = window != 0;
        let total = pos0 + max_n;
        let mut cache_raw = vec![f16::NAN.to_bits(); ring * kv * 256];
        let mut q_all = vec![0f32; max_n * heads * 128];
        let mut gate_all = vec![0f32; max_n * heads * 128];
        let start_p = total.saturating_sub(ring);
        for phys in start_p..total {
            // Spike magnitudes sharply so later blocks exceed earlier row_m by > 30 in log2,
            // guaranteeing lazy-reference softmax `raise` triggers in both ATTN_OP==0 and ATTN_OP==2!
            let (amp, bias) = if phys % 193 == 191 {
                (2.0f32, 3.0f32)
            } else if phys % 47 == 41 {
                (1.5f32, 1.5f32)
            } else {
                (0.8f32, 0.0f32)
            };
            let p_slot = phys % ring;
            let page = p_slot >> 5;
            let pt = p_slot & 31;
            for h in 0..kv {
                let base = (page * kv + h) * 8192;
                for d in 0..128 {
                    let kv_f = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * amp + bias;
                    let vv_f = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.2;
                    cache_raw[base + pt * 128 + d] = f16::from_f32(kv_f).to_bits();
                    cache_raw[base + 4096 + d * 32 + pt] = f16::from_f32(vv_f).to_bits();
                }
            }
        }
        for t in 0..max_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_all[(t * heads + h) * 128 + d] =
                        ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.2 + 1.0;
                    gate_all[(t * heads + h) * 128 + d] =
                        ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], false, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(
            &gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf,
            false, true, is_local,
        )?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = pos0 as u32;
        fwords[1] = max_n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut ref_items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, max_n as u32, true)];
        gpu.run_items(&ref_items, 1)?;
        let mut r = vec![0f32; max_n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;

        let mut g_prev: Option<Vec<f32>> = None;
        for rep in 0..3 {
            let mut nax_items = Vec::new();
            nax.push_items(&params, max_n as u32, AttnMode::Causal, false, true, &mut nax_items);
            gpu.run_items(&nax_items, 1)?;
            let mut g = vec![0f32; max_n * heads * 128];
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let drift = g_prev.as_ref().map_or(0.0f32, |p| p.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
            assert!(
                g.iter().all(|v| v.is_finite()) && max_err < 3e-3 && drift == 0.0,
                "KV_PAGED=1 causal ring={ring} win={window} pos0={pos0} n={max_n} rep={rep}: max_err={max_err} drift={drift}"
            );
            g_prev = Some(g);
        }
        ref_items.clear();
    }
    Ok(())
}

#[test]
fn attn_nax_op3_split_tree_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let (heads, kv, ring) = (32usize, 2usize, 512usize);
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;
    let batch_meta_buf = gpu.alloc((batch::BATCH_META_WORDS * 4) as u64)?;

    // Build a 16-node branching tree with non-trivial ancestor masks.
    let tree_n = 16usize;
    let parents: [i32; 16] = [-1, 0, 1, 2, 1, 4, 2, 6, 0, 8, 9, 4, 5, 3, 7, 10];
    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    for k in 0..tree_n {
        if parents[k] < 0 {
            depths[k] = 0;
            anc_masks[k] = 1u32 << k;
        } else {
            let p = parents[k] as usize;
            depths[k] = depths[p] + 1;
            anc_masks[k] = anc_masks[p] | (1u32 << k);
        }
    }

    // 1. Single-slot ATTN_OP==3 Global (is_local=false, kv_paged=true) across slot_pos = 0 (tree-only),
    //    17 (edge-only, empty splits), and 200 (full pages + raise spikes + partial tail + tree).
    for &slot_pos in &[0usize, 17usize, 200usize] {
        let total = slot_pos + tree_n;
        let mut cache_raw = vec![f16::NAN.to_bits(); ring * kv * 256];
        for phys in 0..total {
            let (amp, bias) = if phys % 67 == 61 { (2.2f32, 3.0f32) } else { (0.8f32, 0.0f32) };
            let page = phys >> 5;
            let pt = phys & 31;
            for h in 0..kv {
                let base = (page * kv + h) * 8192;
                for d in 0..128 {
                    let kv_f = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * amp + bias;
                    let vv_f = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.1;
                    cache_raw[base + pt * 128 + d] = f16::from_f32(kv_f).to_bits();
                    cache_raw[base + 4096 + d * 32 + pt] = f16::from_f32(vv_f).to_bits();
                }
            }
        }
        let mut q_all = vec![0f32; tree_n * heads * 128];
        let mut gate_all = vec![0f32; tree_n * heads * 128];
        for t in 0..tree_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_all[(t * heads + h) * 128 + d] = ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.2 + 0.8;
                    gate_all[(t * heads + h) * 128 + d] = ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, 0u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], false, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(
            &gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf,
            false, true, false,
        )?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = slot_pos as u32;
        fwords[1] = tree_n as u32;
        fwords[2] = 2; // tree mode
        for k in 0..tree_n {
            fwords[8 + k] = slot_pos as u32 + depths[k];
            fwords[264 + k] = anc_masks[k];
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, tree_n as u32, true)];
        nax.push_items(&params, tree_n as u32, AttnMode::Tree, false, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; tree_n * heads * 128];
        let mut g = vec![0f32; tree_n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
        let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
            "ATTN_OP==3 single-slot tree pos={slot_pos}: max_err={max_err}"
        );
    }

    // 2. Multi-slot ATTN_BATCHED=1 ATTN_OP==3 Global (glob_base = 0 and glob_base = 256, pos = 17 and 200).
    let slot_bases = [0usize, 256usize];
    let slot_poss = [17usize, 200usize];
    let total_cache_rows = 512usize;
    let mut cache_raw = vec![f16::NAN.to_bits(); total_cache_rows * kv * 256];
    let mut q_bat = vec![0f32; 2 * tree_n * heads * 128];
    let mut gate_bat = vec![0f32; 2 * tree_n * heads * 128];
    for si in 0..2 {
        let base_row = slot_bases[si];
        let spos = slot_poss[si];
        for phys in 0..(spos + tree_n) {
            let abs_row = base_row + phys;
            let (amp, bias) = if phys % 67 == 61 { (2.0f32, 2.8f32) } else { (0.8f32, 0.0f32) };
            let page = abs_row >> 5;
            let pt = abs_row & 31;
            for h in 0..kv {
                let base = (page * kv + h) * 8192;
                for d in 0..128 {
                    let kv_f = ((abs_row * 19 + h * 29 + d * 3) as f32 * 0.13).sin() * amp + bias;
                    let vv_f = ((abs_row * 23 + h * 11 + d * 5) as f32 * 0.17).cos() * 1.1;
                    cache_raw[base + pt * 128 + d] = f16::from_f32(kv_f).to_bits();
                    cache_raw[base + 4096 + d * 32 + pt] = f16::from_f32(vv_f).to_bits();
                }
            }
        }
        for t in 0..tree_n {
            let row = si * tree_n + t;
            for h in 0..heads {
                for d in 0..128 {
                    q_bat[(row * heads + h) * 128 + d] = ((row * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.1 + 0.7;
                    gate_bat[(row * heads + h) * 128 + d] = ((row * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
    }
    let q_buf = upload(&gpu, &q_bat)?;
    let gate_buf = upload(&gpu, &gate_bat)?;
    let cache_buf = upload(&gpu, &cache_raw)?;
    let out_bat = gpu.alloc((2 * tree_n * heads * 128 * 4) as u64)?;
    let nax_bat = attn_nax::TargetAttnNaxBatch::new(
        &gpu, &q_buf, &cache_buf, &gate_buf, &out_bat, &p_out, &p_stats, &frame_buf, &batch_meta_buf,
        false, true, false,
    )?;
    let mut rows = Vec::new();
    let mut ancs = Vec::new();
    let mut tiles = Vec::new();
    for si in 0..2 {
        let row0 = (si * tree_n) as u32;
        let spos = slot_poss[si] as u32;
        let gbase = slot_bases[si] as u32;
        for k in 0..tree_n {
            rows.push(batch::BatchRow { pos: spos + depths[k], phys_rel: spos + k as u32, swa_base: 0, glob_base: gbase });
            ancs.push(anc_masks[k]);
        }
        for local in (0..tree_n).step_by(2) {
            tiles.push(batch::BatchTile {
                row0: row0 + local as u32,
                tile_n: 2,
                slot_pos: spos,
                slot_row0: row0,
                slot_n: tree_n as u32,
                swa_base: 0,
                glob_base: gbase,
                flags: 2,
            });
        }
    }
    let mut bmeta = vec![0u32; batch::BATCH_META_WORDS as usize];
    let r_u32: &[u32] = bytemuck::cast_slice(&rows);
    let t_u32: &[u32] = bytemuck::cast_slice(&tiles);
    bmeta[..r_u32.len()].copy_from_slice(r_u32);
    bmeta[4096..4096 + ancs.len()].copy_from_slice(&ancs);
    bmeta[5120..5120 + t_u32.len()].copy_from_slice(t_u32);
    gpu.write_buf(&batch_meta_buf, bytemuck::cast_slice(&bmeta))?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, (2 * tree_n) as u32, 0, 0]))?;
    let params_b = [heads as u32, kv as u32, total_cache_rows as u32, 0u32, 0, 0, 0, 0];
    let mut bitems = Vec::new();
    nax_bat.push_verify(&params_b, tiles.len() as u32, (2 * tree_n) as u32, true, &mut bitems);
    gpu.run_items(&bitems, 1)?;
    let mut got_bat = vec![0f32; 2 * tree_n * heads * 128];
    gpu.read_buf(&out_bat, bytemuck::cast_slice_mut(&mut got_bat))?;

    // Compare each batched slot against single-slot OP 3 on its isolated cache slice.
    for si in 0..2 {
        let base_row = slot_bases[si];
        let spos = slot_poss[si];
        let slice_pages = (spos + tree_n).div_ceil(32);
        let start_page = base_row >> 5;
        let sub_cache = upload(&gpu, &cache_raw[start_page * kv * 8192..(start_page + slice_pages) * kv * 8192])?;
        let sub_q = upload(&gpu, &q_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128])?;
        let sub_g = upload(&gpu, &gate_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128])?;
        let out_ref = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&sub_q, &sub_cache, &sub_g, &out_ref, &frame_buf], false, false, true)?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = spos as u32;
        fwords[1] = tree_n as u32;
        fwords[2] = 2;
        for k in 0..tree_n {
            fwords[8 + k] = spos as u32 + depths[k];
            fwords[264 + k] = anc_masks[k];
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let par_s = [heads as u32, kv as u32, (slice_pages * 32) as u32, 0u32, 0, 0, 0, 0];
        gpu.run_items(&[Item::Dispatch2(&p3, bytemuck::cast_slice(&par_s), heads as u32, tree_n as u32, true)], 1)?;
        let mut r = vec![0f32; tree_n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        let g = &got_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128];
        let max_err = r.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_err < 3e-3,
            "ATTN_OP==3 batched slot={si} glob_base={base_row} pos={spos}: max_err={max_err}"
        );
    }
    Ok(())
}

#[test]
fn glimmer_multislot_batch_attn_matches_single_slot_ref() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    use super::batch::{BatchRow, BatchTile, BATCH_META_WORDS};

    // 3 slots with distinct positions (including SWA ring wrap in slot 1) + NaN-poisoned unallocated slots.
    let (heads, kv, swa_ring, win) = (32usize, 2usize, 96usize, 64usize);
    let n_slots = 3usize;
    let total_swa_rows = n_slots * swa_ring;
    let mut cache_raw = vec![f16::NAN.to_bits(); total_swa_rows * kv * 256];
    let slot_hist = [40usize, 115usize, 19usize]; // slot 1 wraps ring=96!
    let slot_lens = [7usize, 10usize, 5usize];
    let total_n: usize = slot_lens.iter().sum();

    let fill_slot_kv = |raw: &mut [u16], base: usize, ring: usize, pos: usize, slot_id: usize| {
        for h in 0..kv {
            let p_slot = base + (pos % ring);
            let off = (p_slot * kv + h) * 256;
            for d in 0..128 {
                let seed = (slot_id * 1000 + pos * 17 + h * 31 + d * 3) as f32;
                raw[off + d] = f16::from_f32((seed * 0.07).sin() * 0.6).to_bits();
                raw[off + 128 + d] = f16::from_f32((seed * 0.11).cos() * 0.6).to_bits();
            }
        }
    };
    for s in 0..n_slots {
        let end = slot_hist[s] + slot_lens[s];
        let start = end.saturating_sub(swa_ring);
        for pos in start..end {
            fill_slot_kv(&mut cache_raw, s * swa_ring, swa_ring, pos, s);
        }
    }

    let q_all: Vec<f32> = (0..total_n * heads * 128)
        .map(|i| ((i * 13 + 7) as f32 * 0.05).sin() * 0.7)
        .collect();
    let gate_all: Vec<f32> = (0..total_n * heads * 128)
        .map(|i| ((i * 5 + 3) as f32 * 0.03).cos())
        .collect();

    let qb = upload(&gpu, &q_all)?;
    let gb = upload(&gpu, &gate_all)?;
    let cb = upload(&gpu, &cache_raw)?;
    let out_b = gpu.alloc((total_n * heads * 128 * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let meta_buf = gpu.alloc((BATCH_META_WORDS * 4) as u64)?;

    let batch_nax = attn_nax::TargetAttnNaxBatch::new(
        &gpu, &qb, &cb, &gb, &out_b, &p_out, &p_stats, &frame_buf, &meta_buf, false, false, true,
    )?;
    let params = [heads as u32, kv as u32, swa_ring as u32, win as u32, 0, 0, 0, 0];

    // 1. Batched ragged prefill (causal, M=32, SPLITS=1) across 3 slots vs single-slot OP 3 reference.
    let mut rows = Vec::new();
    let mut tiles = Vec::new();
    let mut row_off = 0u32;
    for s in 0..n_slots {
        let len = slot_lens[s];
        let pos0 = slot_hist[s] as u32;
        let swa_base = (s * swa_ring) as u32;
        for k in 0..len {
            rows.push(BatchRow { pos: pos0 + k as u32, phys_rel: pos0 + k as u32, swa_base, glob_base: 0 });
        }
        let mut local = 0usize;
        while local < len {
            let tn = (len - local).min(2) as u32;
            tiles.push(BatchTile {
                row0: row_off + local as u32,
                tile_n: tn,
                slot_pos: pos0,
                slot_row0: row_off,
                slot_n: len as u32,
                swa_base,
                glob_base: 0,
                flags: 0,
            });
            local += tn as usize;
        }
        row_off += len as u32;
    }
    let mut meta_words = vec![0u32; BATCH_META_WORDS as usize];
    let r_u32: &[u32] = bytemuck::cast_slice(&rows);
    meta_words[..r_u32.len()].copy_from_slice(r_u32);
    let t_u32: &[u32] = bytemuck::cast_slice(&tiles);
    meta_words[5120..5120 + t_u32.len()].copy_from_slice(t_u32);
    gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, total_n as u32, 0, 0]))?;
    let mut items = Vec::new();
    batch_nax.push_prefill(&params, tiles.len() as u32, true, &mut items);
    gpu.run_items(&items, 1)?;
    let mut got_prefill = vec![0f32; total_n * heads * 128];
    gpu.read_buf(&out_b, bytemuck::cast_slice_mut(&mut got_prefill))?;

    // Compare each slot against single-slot OP 3 reference using that slot's KV slice.
    let mut cur_row = 0usize;
    for s in 0..n_slots {
        let len = slot_lens[s];
        let s_kv = &cache_raw[s * swa_ring * kv * 256..(s + 1) * swa_ring * kv * 256];
        let s_q = &q_all[cur_row * heads * 128..(cur_row + len) * heads * 128];
        let s_g = &gate_all[cur_row * heads * 128..(cur_row + len) * heads * 128];
        let sqb = upload(&gpu, s_q)?;
        let sgb = upload(&gpu, s_g)?;
        let scb = upload(&gpu, s_kv)?;
        let sob = gpu.alloc((s_q.len() * 4) as u64)?;
        let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sqb, &scb, &sgb, &sob, &frame_buf], false)?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[slot_hist[s] as u32, len as u32, 0, 0]))?;
        gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&params), heads as u32, len as u32, true)], 1)?;
        let mut ref_out = vec![0f32; s_q.len()];
        gpu.read_buf(&sob, bytemuck::cast_slice_mut(&mut ref_out))?;
        let got_slice = &got_prefill[cur_row * heads * 128..(cur_row + len) * heads * 128];
        let err = ref_out.iter().zip(got_slice).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            got_slice.iter().all(|v| v.is_finite()) && err < 2e-3,
            "Batch prefill slot {s} (hist={}, len={len}) max diff {err}",
            slot_hist[s]
        );
        cur_row += len;
    }

    // 2. Batched Tree verify (M=32, SPLITS=4, flags=2) across 3 slots (8 nodes/slot = 24 rows).
    let tree_n = 8usize;
    let total_t = n_slots * tree_n;
    let depths = [0u32, 1, 1, 2, 2, 3, 3, 4];
    let ancs = [0b0000_0001u32, 0b0000_0011, 0b0000_0101, 0b0000_1011, 0b0001_0101, 0b0010_1011, 0b0101_0101, 0b1010_1011];
    let qt_all: Vec<f32> = (0..total_t * heads * 128).map(|i| ((i * 19 + 5) as f32 * 0.04).sin() * 0.6).collect();
    let gt_all: Vec<f32> = (0..total_t * heads * 128).map(|i| ((i * 7 + 1) as f32 * 0.03).cos()).collect();
    for s in 0..n_slots {
        for c in 0..tree_n {
            fill_slot_kv(&mut cache_raw, s * swa_ring, swa_ring, slot_hist[s] + c, s);
        }
    }
    let qtb = upload(&gpu, &qt_all)?;
    let gtb = upload(&gpu, &gt_all)?;
    let ctb = upload(&gpu, &cache_raw)?;
    let otb = gpu.alloc((total_t * heads * 128 * 4) as u64)?;
    let batch_tree = attn_nax::TargetAttnNaxBatch::new(
        &gpu, &qtb, &ctb, &gtb, &otb, &p_out, &p_stats, &frame_buf, &meta_buf, false, false, true,
    )?;
    let mut t_rows = Vec::new();
    let mut t_ancs = Vec::new();
    let mut t_tiles = Vec::new();
    for s in 0..n_slots {
        let row0 = (s * tree_n) as u32;
        let pos0 = slot_hist[s] as u32;
        let swa_base = (s * swa_ring) as u32;
        for c in 0..tree_n {
            t_rows.push(BatchRow { pos: pos0 + depths[c], phys_rel: pos0 + c as u32, swa_base, glob_base: 0 });
            t_ancs.push(ancs[c]);
        }
        for k in (0..tree_n).step_by(2) {
            t_tiles.push(BatchTile {
                row0: row0 + k as u32,
                tile_n: 2,
                slot_pos: pos0,
                slot_row0: row0,
                slot_n: tree_n as u32,
                swa_base,
                glob_base: 0,
                flags: 2,
            });
        }
    }
    meta_words.fill(0);
    let tr_u32: &[u32] = bytemuck::cast_slice(&t_rows);
    meta_words[..tr_u32.len()].copy_from_slice(tr_u32);
    meta_words[4096..4096 + t_ancs.len()].copy_from_slice(&t_ancs);
    let tt_u32: &[u32] = bytemuck::cast_slice(&t_tiles);
    meta_words[5120..5120 + tt_u32.len()].copy_from_slice(tt_u32);
    gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, total_t as u32, 0, 0]))?;
    let mut items = Vec::new();
    batch_tree.push_verify(&params, t_tiles.len() as u32, total_t as u32, true, &mut items);
    gpu.run_items(&items, 1)?;
    let mut got_tree = vec![0f32; total_t * heads * 128];
    gpu.read_buf(&otb, bytemuck::cast_slice_mut(&mut got_tree))?;

    for s in 0..n_slots {
        let s_kv = &cache_raw[s * swa_ring * kv * 256..(s + 1) * swa_ring * kv * 256];
        let s_q = &qt_all[s * tree_n * heads * 128..(s + 1) * tree_n * heads * 128];
        let s_g = &gt_all[s * tree_n * heads * 128..(s + 1) * tree_n * heads * 128];
        let sqb = upload(&gpu, s_q)?;
        let sgb = upload(&gpu, s_g)?;
        let scb = upload(&gpu, s_kv)?;
        let sob = gpu.alloc((s_q.len() * 4) as u64)?;
        let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sqb, &scb, &sgb, &sob, &frame_buf], false)?;
        let mut fw = vec![0u32; FRAME_WORDS as usize];
        fw[0] = slot_hist[s] as u32;
        fw[1] = tree_n as u32;
        fw[2] = 2;
        for c in 0..tree_n {
            fw[8 + c] = slot_hist[s] as u32 + depths[c];
            fw[264 + c] = ancs[c];
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fw))?;
        gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&params), heads as u32, tree_n as u32, true)], 1)?;
        let mut ref_out = vec![0f32; s_q.len()];
        gpu.read_buf(&sob, bytemuck::cast_slice_mut(&mut ref_out))?;
        let got_slice = &got_tree[s * tree_n * heads * 128..(s + 1) * tree_n * heads * 128];
        let err = ref_out.iter().zip(got_slice).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            got_slice.iter().all(|v| v.is_finite()) && err < 2e-3,
            "Batch tree verify slot {s} max diff {err}"
        );
    }

    // 3. Batched Q8_0 KV (is_local=true, SWA) + Global KV (is_local=false, glob_base > 0)
    //    + TargetAttnNaxBatch::push_decode + DraftAttnNaxBatch + OP 2 BATCH_META + OP 19 multi-slot!
    {
        // 3a. TargetAttnNaxBatch::push_decode on Global KV (glob_base > 0) across 3 slots [35, 62, 18].
        let g_ctx0 = 64usize;
        let g_batch_ctx = 64usize;
        let g_total_rows = g_ctx0 + 2 * g_batch_ctx;
        let g_cache = gpu.alloc((g_total_rows * kv * 256 * 2) as u64)?;
        let g_pos = [35usize, 62usize, 18usize];
        let g_bases = [0u32, g_ctx0 as u32, (g_ctx0 + g_batch_ctx) as u32];
        let mut g_raw = vec![f16::NAN.to_bits(); g_total_rows * kv * 256];
        for s in 0..3usize {
            for pos in 0..=g_pos[s] {
                for h in 0..kv {
                    let off = ((g_bases[s] as usize + pos) * kv + h) * 256;
                    for d in 0..128 {
                        let seed = (s * 777 + pos * 19 + h * 11 + d * 5) as f32;
                        g_raw[off + d] = f16::from_f32((seed * 0.06).sin() * 0.5).to_bits();
                        g_raw[off + 128 + d] = f16::from_f32((seed * 0.09).cos() * 0.5).to_bits();
                    }
                }
            }
        }
        gpu.write_buf(&g_cache, bytemuck::cast_slice(&g_raw))?;
        let dq_all: Vec<f32> = (0..3 * heads * 128).map(|i| ((i * 11 + 3) as f32 * 0.05).sin() * 0.6).collect();
        let dg_all: Vec<f32> = (0..3 * heads * 128).map(|i| ((i * 3 + 1) as f32 * 0.04).cos()).collect();
        let dqb = upload(&gpu, &dq_all)?;
        let dgb = upload(&gpu, &dg_all)?;
        let dob = gpu.alloc((3 * heads * 128 * 4) as u64)?;
        let g_batch = attn_nax::TargetAttnNaxBatch::new(
            &gpu, &dqb, &g_cache, &dgb, &dob, &p_out, &p_stats, &frame_buf, &meta_buf, false, false, false,
        )?;
        let g_params = [heads as u32, kv as u32, g_ctx0 as u32, 0u32, 0, 0, 0, 0];
        let mut drows = Vec::new();
        let mut dtiles = Vec::new();
        for s in 0..3usize {
            drows.push(BatchRow { pos: g_pos[s] as u32, phys_rel: g_pos[s] as u32, swa_base: 0, glob_base: g_bases[s] });
            dtiles.push(BatchTile {
                row0: s as u32,
                tile_n: 1,
                slot_pos: g_pos[s] as u32,
                slot_row0: s as u32,
                slot_n: 1,
                swa_base: 0,
                glob_base: g_bases[s],
                flags: 0,
            });
        }
        meta_words.fill(0);
        let dr_u32: &[u32] = bytemuck::cast_slice(&drows);
        meta_words[..dr_u32.len()].copy_from_slice(dr_u32);
        let dt_u32: &[u32] = bytemuck::cast_slice(&dtiles);
        meta_words[5120..5120 + dt_u32.len()].copy_from_slice(dt_u32);
        gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 3u32, 0, 0]))?;
        let mut items = Vec::new();
        g_batch.push_decode(&g_params, 3, 3, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut got_dec = vec![0f32; 3 * heads * 128];
        gpu.read_buf(&dob, bytemuck::cast_slice_mut(&mut got_dec))?;
        for s in 0..3usize {
            let s_kv = &g_raw[g_bases[s] as usize * kv * 256..(g_bases[s] as usize + g_batch_ctx) * kv * 256];
            let s_q = &dq_all[s * heads * 128..(s + 1) * heads * 128];
            let s_g = &dg_all[s * heads * 128..(s + 1) * heads * 128];
            let sqb = upload(&gpu, s_q)?;
            let sgb = upload(&gpu, s_g)?;
            let scb = upload(&gpu, s_kv)?;
            let sob = gpu.alloc((s_q.len() * 4) as u64)?;
            let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sqb, &scb, &sgb, &sob, &frame_buf], false)?;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[g_pos[s] as u32, 1u32, 0, 0]))?;
            gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&g_params), heads as u32, 1, true)], 1)?;
            let mut ref_out = vec![0f32; s_q.len()];
            gpu.read_buf(&sob, bytemuck::cast_slice_mut(&mut ref_out))?;
            let got_s = &got_dec[s * heads * 128..(s + 1) * heads * 128];
            let err = ref_out.iter().zip(got_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(got_s.iter().all(|v| v.is_finite()) && err < 2e-3, "Global batch decode slot {s}: err={err}");
        }

        // 3b. OP 2 BATCH_META (Q8_0 KV) + TargetAttnNaxBatch (KV_Q8 == 1) across 2 slots.
        let q8_ring = 64usize;
        let q8_row_words = kv * 68;
        let q8_cache = gpu.alloc((2 * q8_ring * q8_row_words * 4) as u64)?;
        let q8_q = upload(&gpu, &q_all[..4 * heads * 128])?;
        let q8_k: Vec<f32> = (0..4 * kv * 128).map(|i| ((i * 7 + 2) as f32 * 0.05).sin()).collect();
        let q8_v: Vec<f32> = (0..4 * kv * 128).map(|i| ((i * 9 + 5) as f32 * 0.05).cos()).collect();
        let q8_kb = upload(&gpu, &q8_k)?;
        let q8_vb = upload(&gpu, &q8_v)?;
        let q8_qw = upload(&gpu, &[1.0f32; 128])?;
        let q8_kw = upload(&gpu, &[1.0f32; 128])?;
        let inv_f: Vec<f32> = (0..64).map(|i| 10000.0f32.powf(-(i as f32) / 64.0)).collect();
        let q8_inv = upload(&gpu, &inv_f)?;
        let q8_g = upload(&gpu, &gate_all[..4 * heads * 128])?;
        let q8_o = gpu.alloc((4 * heads * 128 * 4) as u64)?;
        let q8_op2 = pipeline_with_kv_opts(
            &gpu, 2, 0, &[&q8_q, &q8_kb, &q8_vb, &q8_qw, &q8_kw, &q8_cache, &q8_inv, &frame_buf, &meta_buf], true, true, false,
        )?;
        let q8_batch = attn_nax::TargetAttnNaxBatch::new(
            &gpu, &q8_q, &q8_cache, &q8_g, &q8_o, &p_out, &p_stats, &frame_buf, &meta_buf, true, false, true,
        )?;
        let q8_params = [heads as u32, kv as u32, q8_ring as u32, win as u32, 1e-6f32.to_bits(), 0, 0, 0];
        let q8_rows = [
            BatchRow { pos: 0, phys_rel: 0, swa_base: 0, glob_base: 0 },
            BatchRow { pos: 1, phys_rel: 1, swa_base: 0, glob_base: 0 },
            BatchRow { pos: 0, phys_rel: 0, swa_base: q8_ring as u32, glob_base: 0 },
            BatchRow { pos: 1, phys_rel: 1, swa_base: q8_ring as u32, glob_base: 0 },
        ];
        let q8_tiles = [
            BatchTile { row0: 0, tile_n: 2, slot_pos: 0, slot_row0: 0, slot_n: 2, swa_base: 0, glob_base: 0, flags: 0 },
            BatchTile { row0: 2, tile_n: 2, slot_pos: 0, slot_row0: 2, slot_n: 2, swa_base: q8_ring as u32, glob_base: 0, flags: 0 },
        ];
        meta_words.fill(0);
        let r_w: &[u32] = bytemuck::cast_slice(&q8_rows);
        meta_words[..r_w.len()].copy_from_slice(r_w);
        let t_w: &[u32] = bytemuck::cast_slice(&q8_tiles);
        meta_words[5120..5120 + t_w.len()].copy_from_slice(t_w);
        gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 4u32, 0, 0]))?;
        let mut q8_items = vec![Item::Dispatch2(&q8_op2, bytemuck::cast_slice(&q8_params), (heads + kv) as u32, 4, true)];
        q8_batch.push_prefill(&q8_params, 2, true, &mut q8_items);
        gpu.run_items(&q8_items, 1)?;
        let mut q8_got = vec![0f32; 4 * heads * 128];
        gpu.read_buf(&q8_o, bytemuck::cast_slice_mut(&mut q8_got))?;
        assert!(q8_got.iter().all(|v| v.is_finite()), "Q8_0 batched OP2+NAX produced non-finite values");
        let mut q8_cache_host = vec![0u32; 2 * q8_ring * q8_row_words];
        gpu.read_buf(&q8_cache, bytemuck::cast_slice_mut(&mut q8_cache_host))?;
        let mut q8_q_host = vec![0f32; 4 * heads * 128];
        gpu.read_buf(&q8_q, bytemuck::cast_slice_mut(&mut q8_q_host))?;
        for s in 0..2usize {
            let sq = upload(&gpu, &q8_q_host[s * 2 * heads * 128..(s + 1) * 2 * heads * 128])?;
            let sg = upload(&gpu, &gate_all[s * 2 * heads * 128..(s + 1) * 2 * heads * 128])?;
            let sc = upload(&gpu, &q8_cache_host[s * q8_ring * q8_row_words..(s + 1) * q8_ring * q8_row_words])?;
            let so = gpu.alloc((2 * heads * 128 * 4) as u64)?;
            let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sq, &sc, &sg, &so, &frame_buf], true)?;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 2u32, 0, 0]))?;
            gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&q8_params), heads as u32, 2, true)], 1)?;
            let mut ref_o = vec![0f32; 2 * heads * 128];
            gpu.read_buf(&so, bytemuck::cast_slice_mut(&mut ref_o))?;
            let got_s = &q8_got[s * 2 * heads * 128..(s + 1) * 2 * heads * 128];
            let err = ref_o.iter().zip(got_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 3e-3, "Q8_0 batched OP2+NAX slot {s} max diff {err}");
        }

        // 3b-verify. TargetAttnNaxBatch KV_Q8 tree-verify: SPLITS=4 vs SPLITS=1 (SWA shortcut) vs OP 3.
        {
            let v_ring = 64usize;
            let v_row_words = kv * 68;
            let v_n_slots = 3usize;
            let v_tree = 8usize;
            let v_pos = 38usize; // > 32 so multiple Q8 blocks + tree block
            let v_total = v_n_slots * v_tree; // 24 rows -> 12 tiles -> 12*2=24 >= 20 -> SPLITS=1 shortcut!
            let mut v_cache_host = vec![0u32; v_n_slots * v_ring * v_row_words];
            for s in 0..v_n_slots {
                for p in 0..(v_pos + v_tree) {
                    for h in 0..kv {
                        let base = ((s * v_ring + (p % v_ring)) * kv + h) * 68;
                        let kd = f16::from_f32(0.015f32).to_bits();
                        let vd = f16::from_f32(0.015f32).to_bits();
                        for blk in 0..2 {
                            v_cache_host[base + 32 + blk] = (kd as u32) | ((kd as u32) << 16);
                            v_cache_host[base + 66 + blk] = (vd as u32) | ((vd as u32) << 16);
                        }
                        for w in 0..32 {
                            let seed = (s * 97 + p * 17 + h * 11 + w * 3) as i32;
                            let k4 = [((seed % 41) - 20) as i8, (((seed + 7) % 41) - 20) as i8, (((seed + 13) % 41) - 20) as i8, (((seed + 19) % 41) - 20) as i8];
                            let v4 = [(((seed + 5) % 41) - 20) as i8, (((seed + 11) % 41) - 20) as i8, (((seed + 17) % 41) - 20) as i8, (((seed + 23) % 41) - 20) as i8];
                            v_cache_host[base + w] = u32::from_ne_bytes(k4.map(|x| x as u8));
                            v_cache_host[base + 34 + w] = u32::from_ne_bytes(v4.map(|x| x as u8));
                        }
                    }
                }
            }
            let vq: Vec<f32> = (0..v_total * heads * 128).map(|i| ((i * 11 + 3) as f32 * 0.03).sin()).collect();
            let vg: Vec<f32> = (0..v_total * heads * 128).map(|i| ((i * 7 + 1) as f32 * 0.05).cos()).collect();
            let vqb = upload(&gpu, &vq)?;
            let vgb = upload(&gpu, &vg)?;
            let vcb = upload(&gpu, &v_cache_host)?;
            let vob = gpu.alloc((v_total * heads * 128 * 4) as u64)?;
            let vpo = gpu.alloc((attn_nax::SWA_VERIFY_SPLITS as u64) * 48 * (heads as u64) * 128 * 4)?;
            let vps = gpu.alloc((attn_nax::SWA_VERIFY_SPLITS as u64) * 48 * (heads as u64) * 8)?;
            let vbatch = attn_nax::TargetAttnNaxBatch::new(
                &gpu, &vqb, &vcb, &vgb, &vob, &vpo, &vps, &frame_buf, &meta_buf, true, false, true,
            )?;
            let vparams = [heads as u32, kv as u32, v_ring as u32, win as u32, 0, 0, 0, 0];
            // Branching tree: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6 -> 7
            let depths = [0u32, 1, 2, 3, 1, 2, 2, 3];
            let ancs = [0b00000001u32, 0b00000011, 0b00000111, 0b00001111, 0b00010001, 0b00110001, 0b01000011, 0b11000011];
            let mut v_rows = Vec::new();
            let mut v_ancs = Vec::new();
            let mut v_tiles = Vec::new();
            for s in 0..v_n_slots {
                let row0 = (s * v_tree) as u32;
                let swa_base = (s * v_ring) as u32;
                for k in 0..v_tree {
                    v_rows.push(BatchRow { pos: v_pos as u32 + depths[k], phys_rel: v_pos as u32 + k as u32, swa_base, glob_base: 0 });
                    v_ancs.push(ancs[k]);
                }
                for t0 in (0..v_tree).step_by(2) {
                    v_tiles.push(BatchTile {
                        row0: row0 + t0 as u32, tile_n: 2, slot_pos: v_pos as u32, slot_row0: row0,
                        slot_n: v_tree as u32, swa_base, glob_base: 0, flags: 2,
                    });
                }
            }
            meta_words.fill(0);
            let rw: &[u32] = bytemuck::cast_slice(&v_rows);
            meta_words[..rw.len()].copy_from_slice(rw);
            meta_words[4096..4096 + v_ancs.len()].copy_from_slice(&v_ancs);
            let tw: &[u32] = bytemuck::cast_slice(&v_tiles);
            meta_words[5120..5120 + tw.len()].copy_from_slice(tw);
            gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, v_total as u32, 0, 0]))?;
            let mut vitems = Vec::new();
            vbatch.push_verify(&vparams, v_tiles.len() as u32, v_total as u32, true, &mut vitems);
            gpu.run_items(&vitems, 1)?;
            let mut vgot = vec![0f32; v_total * heads * 128];
            gpu.read_buf(&vob, bytemuck::cast_slice_mut(&mut vgot))?;
            for s in 0..v_n_slots {
                let sq = upload(&gpu, &vq[s * v_tree * heads * 128..(s + 1) * v_tree * heads * 128])?;
                let sg = upload(&gpu, &vg[s * v_tree * heads * 128..(s + 1) * v_tree * heads * 128])?;
                let sc = upload(&gpu, &v_cache_host[s * v_ring * v_row_words..(s + 1) * v_ring * v_row_words])?;
                let so = gpu.alloc((v_tree * heads * 128 * 4) as u64)?;
                let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sq, &sc, &sg, &so, &frame_buf], true)?;
                let mut f3 = vec![0u32; 520];
                f3[0] = v_pos as u32;
                f3[1] = v_tree as u32;
                f3[2] = 2;
                for k in 0..v_tree {
                    f3[8 + k] = v_pos as u32 + depths[k];
                    f3[264 + k] = ancs[k];
                }
                gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f3))?;
                gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&vparams), heads as u32, v_tree as u32, true)], 1)?;
                let mut ref_o = vec![0f32; v_tree * heads * 128];
                gpu.read_buf(&so, bytemuck::cast_slice_mut(&mut ref_o))?;
                let got_s = &vgot[s * v_tree * heads * 128..(s + 1) * v_tree * heads * 128];
                let err = ref_o.iter().zip(got_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(got_s.iter().all(|v| v.is_finite()) && err < 3e-3, "Q8_0 tree verify SPLITS=1 slot {s} max diff {err}");
            }
        }

        // 3c. DraftAttnNaxBatch (non-causal, 2 slots x 8 rows, slot 1 wraps ring=48) vs single-slot OP 3.
        let (dh, dkv, dring, dwin) = (32usize, 8usize, 48usize, 32usize);
        let mut dc_raw = vec![f16::NAN.to_bits(); 2 * dring * dkv * 256];
        let dpos = [12usize, 44usize];
        for s in 0..2usize {
            for pos in 0..(dpos[s] + 8) {
                for h in 0..dkv {
                    let off = ((s * dring + (pos % dring)) * dkv + h) * 256;
                    for d in 0..128 {
                        let seed = (s * 500 + pos * 13 + h * 7 + d) as f32;
                        dc_raw[off + d] = f16::from_f32((seed * 0.08).sin() * 0.5).to_bits();
                        dc_raw[off + 128 + d] = f16::from_f32((seed * 0.13).cos() * 0.5).to_bits();
                    }
                }
            }
        }
        let dq_v: Vec<f32> = (0..16 * dh * 128).map(|i| ((i * 5 + 3) as f32 * 0.06).sin()).collect();
        let dqb = upload(&gpu, &dq_v)?;
        let dcb = upload(&gpu, &dc_raw)?;
        let dob = gpu.alloc((16 * dh * 128 * 4) as u64)?;
        let dpo = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 48 * (dh as u64) * 128 * 4)?;
        let dps = gpu.alloc((attn_nax::DRAFT_SPLITS as u64) * 48 * (dh as u64) * 8)?;
        let dbatch = attn_nax::DraftAttnNaxBatch::new(&gpu, &dqb, &dcb, &dob, &dpo, &dps, &frame_buf, &meta_buf)?;
        let dparams = [dh as u32, dkv as u32, dring as u32, dwin as u32, 0, 0, 1.0f32.to_bits(), 0];
        let dtiles = [
            BatchTile { row0: 0, tile_n: 8, slot_pos: dpos[0] as u32, slot_row0: 0, slot_n: 8, swa_base: 0, glob_base: 0, flags: 0 },
            BatchTile { row0: 8, tile_n: 8, slot_pos: dpos[1] as u32, slot_row0: 8, slot_n: 8, swa_base: dring as u32, glob_base: 0, flags: 0 },
        ];
        meta_words.fill(0);
        let dt_u32: &[u32] = bytemuck::cast_slice(&dtiles);
        meta_words[5120..5120 + dt_u32.len()].copy_from_slice(dt_u32);
        gpu.write_buf(&meta_buf, bytemuck::cast_slice(&meta_words))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 16u32, 0, 0]))?;
        let mut ditems = Vec::new();
        dbatch.push_items(&dparams, 2, 16, true, &mut ditems);
        gpu.run_items(&ditems, 1)?;
        let mut dgot = vec![0f32; 16 * dh * 128];
        gpu.read_buf(&dob, bytemuck::cast_slice_mut(&mut dgot))?;
        for s in 0..2usize {
            let sq = upload(&gpu, &dq_v[s * 8 * dh * 128..(s + 1) * 8 * dh * 128])?;
            let sc = upload(&gpu, &dc_raw[s * dring * dkv * 256..(s + 1) * dring * dkv * 256])?;
            let so = gpu.alloc((8 * dh * 128 * 4) as u64)?;
            let op3 = pipeline_with_kv(&gpu, 3, 0, &[&sq, &sc, &sq, &so, &frame_buf], false)?;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[dpos[s] as u32, 8u32, 0, 0]))?;
            gpu.run_items(&[Item::Dispatch2(&op3, bytemuck::cast_slice(&dparams), dh as u32, 8, true)], 1)?;
            let mut ref_o = vec![0f32; 8 * dh * 128];
            gpu.read_buf(&so, bytemuck::cast_slice_mut(&mut ref_o))?;
            let got_s = &dgot[s * 8 * dh * 128..(s + 1) * 8 * dh * 128];
            let err = ref_o.iter().zip(got_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(got_s.iter().all(|v| v.is_finite()) && err < 3e-3, "DraftAttnNaxBatch slot {s}: err={err}");
        }

        // 3d. OP 19 multi-slot 1-shot compaction (f_ext[0] == 0xFFFF_FFFFu) across 2 slots (SWA wrap).
        let row_w = 16usize;
        let c_ring = 8usize;
        let mut init_c = vec![0u32; 2 * c_ring * row_w];
        for r in 0..(2 * c_ring) {
            for col in 0..row_w {
                init_c[r * row_w + col] = (r as u32) * 1000 + col as u32;
            }
        }
        let c_buf = upload(&gpu, &init_c)?;
        let op19 = pipeline_with_kv(&gpu, 19, 0, &[&c_buf, &frame_buf], false)?;
        let mut fw19 = vec![0u32; 8 + 2 * 24];
        fw19[0] = 0xFFFF_FFFFu32;
        fw19[1] = 2;
        fw19[8] = 6; fw19[9] = 3; fw19[10] = 0; fw19[11] = 8; fw19[12] = 0; fw19[13] = 8;
        fw19[14] = 0; fw19[15] = 2; fw19[16] = 5;
        fw19[32] = 1; fw19[33] = 3; fw19[34] = 8; fw19[35] = 8; fw19[36] = 8; fw19[37] = 8;
        fw19[38] = 0; fw19[39] = 3; fw19[40] = 4;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fw19))?;
        let p19 = [row_w as u32, 0, c_ring as u32, 1, 0, 0, 0, 0];
        gpu.run_items(&[Item::Dispatch2(&op19, bytemuck::cast_slice(&p19), 1, 2, true)], 1)?;
        let mut after_c = vec![0u32; 2 * c_ring * row_w];
        gpu.read_buf(&c_buf, bytemuck::cast_slice_mut(&mut after_c))?;
        assert_eq!(after_c[6 * row_w], 6000);
        assert_eq!(after_c[7 * row_w], 0);
        assert_eq!(after_c[0 * row_w], 3000);
        assert_eq!(after_c[9 * row_w], 9000);
        assert_eq!(after_c[10 * row_w], 12000);
        assert_eq!(after_c[11 * row_w], 13000);
    }
    Ok(())
}

#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_DRAFT to verify 30B multi-slot prefill, decode & batched DFlash-2 parity"]
fn glimmer_multislot_30b_prefill_decode_and_dflash_parity() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let draft_path = std::env::var("GLIMMER_DRAFT")?;
    let g = Gguf::open(std::path::Path::new(&model_path))?;
    let (gpu, mut model) = Glimmer::open_opts_slots(
        &g,
        8192,
        Some(std::path::Path::new(&draft_path)),
        usize::MAX,
        false,
        3,
        None,
    )?;
    assert_eq!(model.num_slots(), 3);
    model.enable_auto_history_banks(&gpu);

    let tok_words = |words: &[&str]| -> Vec<u32> {
        words
            .iter()
            .filter_map(|s| {
                let bpe = s.replace(' ', "\u{0120}");
                g.vocab
                    .tokens
                    .iter()
                    .position(|t| t == &bpe || t == s)
                    .map(|i| i as u32)
            })
            .collect()
    };
    let shared = tok_words(&[
        "The", " quick", " brown", " fox", " jumps", " over", " the", " lazy",
        " dog", ".", " Please", " answer", " the", " following", " question", " clearly",
        " and", " simply", " in", " plain", " English", " with", " examples", ":",
    ]);
    let tail_a = tok_words(&[
        " Explain", " how", " merge", " sort", " works", " step", " by", " step",
        " and", " state", " its", " worst", " case", " time", " complexity", " in",
        " big", " O", " notation", ".", " Include", " a", " short", " Python",
        " function", " that", " sorts", " a", " list", " of", " numbers", " without",
        " using", " built", " in", " sort", " tools", ".", " Then", " trace",
        " an", " example", " input", " list", " of", " five", " items", ".",
    ]);
    let tail_b = tok_words(&[
        " Describe", " the", " difference", " between", " a", " hash", " table", " and",
        " a", " binary", " search", " tree", " for", " storing", " key", " value",
        " pairs", ".", " Compare", " average", " lookup", " speed", ",", " memory",
        " layout", ",", " and", " ordered", " access", ".", " Give", " one",
        " practical", " use", " case", " for", " each", " data", " structure", " in",
        " real", " systems", " engineering", ".", " Keep", " it", " short", ".",
    ]);
    let tail_c = tok_words(&[
        " Write", " a", " clear", " summary", " of", " how", " TCP", " network",
        " control", " adjusts", " the", " window", " size", " during", " slow", " start",
        " and", " packet", " loss", ".", " Explain", " both", " linear", " growth",
        " and", " fast", " decrease", ",", " and", " explain", " why", " this",
        " keeps", " shared", " networks", " stable", " under", " heavy", " load", ".",
        " Add", " one", " clear", " numeric", " example", " with", " numbers", ".",
    ]);
    let mut p0 = shared.clone();
    p0.extend_from_slice(&tail_a);
    let mut p1 = shared.clone();
    p1.extend_from_slice(&tail_b);
    let mut p2 = shared.clone();
    p2.extend_from_slice(&tail_c);
    assert!(p0.len() >= 65 && p1.len() >= 65 && p2.len() >= 65, "prompt lengths: {}, {}, {}", p0.len(), p1.len(), p2.len());
    let prompts = [p0.as_slice(), p1.as_slice(), p2.as_slice()];

    // 1. Collect c=1 greedy references (10 tokens per prompt).
    let mut refs: Vec<Vec<u32>> = Vec::new();
    for &pr in &prompts {
        model.reset();
        let mut out = Vec::new();
        model.generate(&gpu, pr, 10, None, &mut |t| {
            out.push(t);
            true
        })?;
        assert_eq!(out.len(), 10);
        refs.push(out);
    }

    // 2. Ragged multi-slot prefill + plain batched decode across all 3 slots.
    let mut reqs = [(0usize, prompts[0], None), (1, prompts[1], None), (2, prompts[2], None)];
    let (first, cached_hits) = model.prefill_ragged_slots(&gpu, &mut reqs)?;
    assert_eq!(cached_hits.len(), 3);
    let mut got_plain: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pos = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    let mut cur = first;
    for _ in 1..10 {
        let mut no_samp = [None, None, None];
        let next = model.step_batched_slots(&gpu, &[0, 1, 2], &cur, &pos, &mut no_samp)?;
        for i in 0..3 {
            pos[i] += 1;
            got_plain[i].push(next[i]);
        }
        cur = next;
    }
    let check_slot_parity = |model: &mut Glimmer, label: &str, got: &[Vec<u32>]| -> Result<()> {
        let allow_quant_tie = model.q4ku_active || model.is_kv_q8();
        for i in 0..3 {
            if &got[i][..10] != &refs[i][..10] {
                if allow_quant_tie {
                    let k_diff = got[i].iter().zip(&refs[i]).position(|(a, b)| a != b).unwrap();
                    let mut pfx = prompts[i].to_vec();
                    pfx.extend_from_slice(&refs[i][..k_diff]);
                    model.reset();
                    let (lg, _) = model.eval_logits(&gpu, &pfx)?;
                    let l_top1 = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let l_ref = lg[refs[i][k_diff] as usize];
                    let l_got = lg[got[i][k_diff] as usize];
                    let rank_ref = lg.iter().filter(|&&v| v > l_ref).count();
                    let rank_got = lg.iter().filter(|&&v| v > l_got).count();
                    let gap = (l_top1 - l_ref).max(l_top1 - l_got);
                    let tol = if model.is_kv_q8() { 0.35 } else { 0.25 };
                    assert!(
                        gap < tol && rank_ref < 3 && rank_got < 3,
                        "{label} non-tie mismatch on slot {i} at k={k_diff}: got {} ({l_got:.4}, rank={rank_got}) vs ref {} ({l_ref:.4}, rank={rank_ref}, top1={l_top1:.4}, max_gap={gap:.4}, tol={tol})",
                        got[i][k_diff],
                        refs[i][k_diff],
                    );
                    eprintln!(
                        "  {label} slot {i} k={k_diff}: quantized near-tie verified (got {}={l_got:.4} [r{rank_got}] vs ref {}={l_ref:.4} [r{rank_ref}], top1={l_top1:.4}, max_gap={gap:.4})",
                        got[i][k_diff],
                        refs[i][k_diff],
                    );
                } else {
                    assert_eq!(
                        &got[i][..10],
                        &refs[i][..10],
                        "{label} mismatch on slot {i}: got {:?} vs ref {:?}",
                        &got[i][..10],
                        &refs[i][..10]
                    );
                }
            }
        }
        Ok(())
    };
    check_slot_parity(&mut model, "multi-slot plain decode", &got_plain)?;
    eprintln!("Multi-slot 30B plain prefill+decode: 3/3 slots 10/10 tokens verified!");

    // 3. Ragged prefill + batched DFlash-2 tree speculative decoding (greedy) vs c=1 refs.
    for s in 0..3 {
        model.reset_seq_slot(s)?;
    }
    let mut reqs_spec = [(0usize, prompts[0], None), (1, prompts[1], None), (2, prompts[2], None)];
    let (first, _) = model.prefill_ragged_slots(&gpu, &mut reqs_spec)?;
    let mut got_spec: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pos = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    let mut cur = first;
    let t0 = std::time::Instant::now();
    let mut rounds = 0usize;
    while got_spec.iter().any(|v| v.len() < 10) {
        assert!(model.can_batched_spec_with_samples(&[0, 1, 2], &pos, 3));
        let mut no_samp = [None, None, None];
        let prod = model.step_batched_spec_slots_with_samples(&gpu, &[0, 1, 2], &cur, &pos, &mut no_samp)?;
        rounds += 1;
        for i in 0..3 {
            for &t in &prod[i] {
                pos[i] += 1;
                got_spec[i].push(t);
            }
            cur[i] = *prod[i].last().unwrap();
        }
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
    check_slot_parity(&mut model, "multi-slot greedy batched DFlash-2", &got_spec)?;
    eprintln!(
        "Multi-slot 30B greedy batched DFlash-2: 3/3 slots 10/10 verified in {rounds} rounds ({:.1} ms/round)!",
        dt_ms / rounds as f64
    );

    // 4. Sampled batched DFlash-2 smoke (T=1.0, top_p=0.95, top_k=64 across 3 slots, threaded Rng).
    let cfg = sample::SampleCfg {
        temp: 1.0,
        top_p: 0.95,
        top_k: 64,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let mut rngs = [sample::Rng::new(101), sample::Rng::new(202), sample::Rng::new(303)];
    for s in 0..3 {
        model.reset_seq_slot(s)?;
    }
    let mut cur = {
        let [r0, r1, r2] = &mut rngs;
        let mut s_reqs = [
            (0usize, prompts[0], Some((&cfg, r0))),
            (1, prompts[1], Some((&cfg, r1))),
            (2, prompts[2], Some((&cfg, r2))),
        ];
        model.prefill_ragged_slots(&gpu, &mut s_reqs)?.0
    };
    let mut pos = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    let mut tot_emitted = 0usize;
    let t_s = std::time::Instant::now();
    for _ in 0..4 {
        let [r0, r1, r2] = &mut rngs;
        let mut samp = [Some((&cfg, r0)), Some((&cfg, r1)), Some((&cfg, r2))];
        let prod = model.step_batched_spec_slots_with_samples(&gpu, &[0, 1, 2], &cur, &pos, &mut samp)?;
        for i in 0..3 {
            assert!(!prod[i].is_empty());
            pos[i] += prod[i].len();
            tot_emitted += prod[i].len();
            cur[i] = *prod[i].last().unwrap();
        }
    }
    eprintln!(
        "Multi-slot 30B sampled batched DFlash-2 (4 rounds, 3 slots): {tot_emitted} tokens in {:.1} ms ({:.1} agg tok/s)",
        t_s.elapsed().as_secs_f64() * 1e3,
        tot_emitted as f64 / t_s.elapsed().as_secs_f64()
    );
    Ok(())
}

#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_DRAFT to verify exact DecodeAhead on vs off parity on 30B"]
fn glimmer_decode_ahead_on_vs_off_exact_parity() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let draft_path = std::env::var("GLIMMER_DRAFT")?;
    let g = Gguf::open(std::path::Path::new(&model_path))?;
    // Fixed draft width 15 avoids DraftPacer wall-clock variance so on/off must match bit-for-bit.
    let (gpu, mut model) = Glimmer::open_opts_slots(
        &g,
        8192,
        Some(std::path::Path::new(&draft_path)),
        15,
        false,
        3,
        None,
    )?;
    assert!(model.decode_ahead.is_some(), "expected DecodeAheadGpu to initialize on resident 30B");

    let tok_words = |words: &[&str]| -> Vec<u32> {
        words
            .iter()
            .filter_map(|s| {
                let bpe = s.replace(' ', "\u{0120}");
                g.vocab
                    .tokens
                    .iter()
                    .position(|t| t == &bpe || t == s)
                    .map(|i| i as u32)
            })
            .collect()
    };
    let p0 = tok_words(&[
        "Explain", " how", " merge", " sort", " works", " step", " by", " step",
        " and", " include", " a", " short", " Python", " function", ".",
    ]);
    let p1 = tok_words(&[
        "Describe", " the", " difference", " between", " a", " hash", " table", " and",
        " a", " binary", " search", " tree", " in", " plain", " English", ".",
    ]);
    let p2 = tok_words(&[
        "Write", " a", " brief", " summary", " of", " how", " TCP", " congestion",
        " control", " works", " during", " slow", " start", " and", " loss", ".",
    ]);

    let reset_all = |m: &mut Glimmer| {
        m.reset();
        m.verify_budget = crate::qwen4_spec::VerifyBudget::new();
        m.lookup_acceptance = crate::qwen4_spec::LookupAcceptance::new();
    };

    // 1. Single-slot greedy & sampled (T=1.0, fixed seed) exact on-vs-off parity.
    let scfg = sample::SampleCfg {
        temp: 1.0,
        top_p: 0.95,
        top_k: 64,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    for (label, samp) in [("single-greedy", None), ("single-sampled", Some((&scfg, 0x5EED_1234u64)))] {
        let mut run_once = |ahead: bool| -> Result<Vec<u32>> {
            reset_all(&mut model);
            model.set_decode_ahead_override(Some(ahead));
            let mut out = Vec::new();
            model.generate(&gpu, &p0, 32, samp, &mut |t| {
                out.push(t);
                true
            })?;
            Ok(out)
        };
        let off = run_once(false)?;
        let on = run_once(true)?;
        assert_eq!(on, off, "{label}: DecodeAhead=on diverged from DecodeAhead=off");
        eprintln!("{label}: 32/32 tokens bit-for-bit identical (DecodeAhead on vs off)!");
    }

    // 2. Multi-slot 3-stream greedy + slot-drop abort (3 -> 2 slots) + 3-stream sampled exact parity.
    for (label, sampled) in [("batch-greedy", false), ("batch-sampled", true)] {
        let mut run_batch = |ahead: bool| -> Result<Vec<Vec<u32>>> {
            reset_all(&mut model);
            model.set_decode_ahead_override(Some(ahead));
            let mut rngs = [sample::Rng::new(11), sample::Rng::new(22), sample::Rng::new(33)];
            let first = if sampled {
                let [r0, r1, r2] = &mut rngs;
                let mut reqs = [
                    (0usize, p0.as_slice(), Some((&scfg, r0))),
                    (1, p1.as_slice(), Some((&scfg, r1))),
                    (2, p2.as_slice(), Some((&scfg, r2))),
                ];
                model.prefill_ragged_slots(&gpu, &mut reqs)?.0
            } else {
                let mut reqs = [(0usize, p0.as_slice(), None), (1, p1.as_slice(), None), (2, p2.as_slice(), None)];
                model.prefill_ragged_slots(&gpu, &mut reqs)?.0
            };
            let mut out: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
            let mut pos = [p0.len(), p1.len(), p2.len()];
            let mut cur = first;
            // 4 rounds with all 3 slots (exercises DecodeAhead hits), then drop slot 1 and run 2 rounds on [0, 2] (exercises safe abort!).
            for _ in 0..4 {
                let prod = if sampled {
                    let [r0, r1, r2] = &mut rngs;
                    let mut s = [Some((&scfg, r0)), Some((&scfg, r1)), Some((&scfg, r2))];
                    model.step_batched_spec_slots_with_samples(&gpu, &[0, 1, 2], &cur, &pos, &mut s)?
                } else {
                    let mut s = [None, None, None];
                    model.step_batched_spec_slots_with_samples(&gpu, &[0, 1, 2], &cur, &pos, &mut s)?
                };
                for i in 0..3 {
                    pos[i] += prod[i].len();
                    out[i].extend_from_slice(&prod[i]);
                    cur[i] = *prod[i].last().unwrap();
                }
            }
            model.reset_seq_slot(1)?;
            let mut cur2 = [cur[0], cur[2]];
            let mut pos2 = [pos[0], pos[2]];
            for _ in 0..2 {
                let prod = if sampled {
                    let [r0, _, r2] = &mut rngs;
                    let mut s = [Some((&scfg, r0)), Some((&scfg, r2))];
                    model.step_batched_spec_slots_with_samples(&gpu, &[0, 2], &cur2, &pos2, &mut s)?
                } else {
                    let mut s = [None, None];
                    model.step_batched_spec_slots_with_samples(&gpu, &[0, 2], &cur2, &pos2, &mut s)?
                };
                for (j, slot_idx) in [0usize, 2].iter().enumerate() {
                    pos2[j] += prod[j].len();
                    out[*slot_idx].extend_from_slice(&prod[j]);
                    cur2[j] = *prod[j].last().unwrap();
                }
            }
            model.drop_batch_decode_ahead(&gpu)?;
            Ok(out)
        };
        let off = run_batch(false)?;
        let on = run_batch(true)?;
        assert_eq!(on, off, "{label}: multi-slot DecodeAhead=on diverged from DecodeAhead=off");
        eprintln!(
            "{label}: 3-slot + drop-to-2-slot bit-for-bit identical ({}/{}/{} tokens)!",
            on[0].len(),
            on[1].len(),
            on[2].len()
        );
    }

    model.set_decode_ahead_override(None);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "set GLIMMER_GGUF to verify 30B ANE FFN split accuracy and prefill speedup"]
fn glimmer_ane_ffn_parity_and_bench() -> Result<()> {
    let path = std::env::var("GLIMMER_GGUF").context("set GLIMMER_GGUF")?;
    let g = gguf::Gguf::open(std::path::Path::new(&path))?;
    let ctx: u32 = std::env::var("GLIMMER_ANE_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let gpu = device(&g, ctx)?;
    let mut model = Glimmer::new(&g, &gpu, ctx)?;
    anyhow::ensure!(
        model.ane_ffn.as_ref().is_some_and(|a| a.is_active()),
        "ANE FFN split did not activate on this host"
    );
    let prompt: Vec<u32> = (0..(model.chunk as usize + 16))
        .map(|i| 10 + (i % 400) as u32)
        .collect();

    // 0. Diagnostic: verify layer 0 (set=0) AND layer 1 (set=1) FFN in isolation, plus full-chunk x parity!
    for l in 0..2usize {
        let n = model.chunk;
        let h = model.hidden;
        let x_in: Vec<f32> = (0..(n as usize * h))
            .map(|i| (((((i as u32).wrapping_mul(2654435761u32)) >> 24) as f32) - 128.0) * 0.004)
            .collect();
        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[0u32, n, 0, 0]))?;
        gpu.write_buf(&model.buffers[model.norm_buf], bytemuck::cast_slice(&x_in))?;
        let base = model.pre_steps + l * model.layer_steps;
        let mut gpu_items = Vec::new();
        gpu_items.push(model.steps[1].item(n)); // quant_act(norm -> q8_codes)
        for s in &model.steps[base + 6..base + 8] {
            s.push_items(n, None, AttnMode::Causal, false, &mut gpu_items);
        }
        gpu.run_items(&gpu_items, 1)?;
        let ane = model.ane_ffn.as_ref().unwrap();
        let mut y_ref = vec![0f32; n as usize * h];
        gpu.read_buf(ane.y_out_for_test(&model.buffers), bytemuck::cast_slice_mut(&mut y_ref))?;

        gpu.write_buf(&model.buffers[model.norm_buf], bytemuck::cast_slice(&x_in))?;
        ane.reset_status(&gpu)?;
        let set = l & 1;
        let mut items = Vec::new();
        ane.push_stage_weights(l, set, &mut items);
        items.push(model.steps[1].item(n)); // quant_act(norm -> q8_codes)
        ane.push_rotate_pack(0, &mut items);
        let (ready, done) = ane.next_event_pair();
        items.push(Item::SignalEvent(ane.event(), ready));
        let (fused_p, down_p) = ane.layer_gpu_params(l);
        items.push(q4ku::fused_ffn_item(
            &model.steps[base + 6].pipe,
            model.steps[base + 6].fused_ffn_prefill.as_ref().unwrap(),
            fused_p,
            n,
            ane.gpu_channels,
            true,
        ));
        items.push(q4ku::matmul_item_prefill(model.steps[base + 7].q4ku.as_ref().unwrap(), down_p, n, ane.hidden, true));
        items.push(Item::WaitEvent(ane.event(), done));
        ane.push_join(0, &mut items);
        let tk = gpu.run_items_async(&items)?;
        ane.enqueue_jobs(&[(set, 0, ready, done)])?;
        gpu.wait_cmd(tk)?;
        ane.finish_and_check(&gpu)?;
        let mut y_joined = vec![0f32; n as usize * h];
        gpu.read_buf(ane.y_out_for_test(&model.buffers), bytemuck::cast_slice_mut(&mut y_joined))?;

        let mut e_join = 0.0f64;
        let mut r_sq = 0.0f64;
        for i in 0..y_ref.len() {
            let d = (y_ref[i] - y_joined[i]) as f64;
            e_join += d * d;
            r_sq += (y_ref[i] as f64) * (y_ref[i] as f64);
        }
        eprintln!(
            "Layer {l} (set={set}) FFN diag: ref_rms={:.5} joined_rel_rmse={:.5}",
            (r_sq / y_ref.len() as f64).sqrt(),
            (e_join / r_sq.max(1e-12)).sqrt(),
        );
    }
    // Check full 52-layer chunk x_out (buffers[1]) directly: run_chunk_ane vs prefill_chunk!
    {
        let n = model.chunk;
        let inputs = model.embed_tokens(&prompt[..n as usize])?;
        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[0u32, n, 0, 0]))?;
        gpu.write_buf(&model.buffers[1], bytemuck::cast_slice(&inputs))?;
        model.run_chunk_ane(&gpu, true)?;
        let mut x_ane = vec![0f32; n as usize * model.hidden];
        gpu.read_buf(&model.buffers[1], bytemuck::cast_slice_mut(&mut x_ane))?;

        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[0u32, n, 0, 0]))?;
        gpu.write_buf(&model.buffers[1], bytemuck::cast_slice(&inputs))?;
        gpu.submit_recorded(model.prefill_chunk.as_ref().unwrap())?;
        let mut x_gpu = vec![0f32; n as usize * model.hidden];
        gpu.read_buf(&model.buffers[1], bytemuck::cast_slice_mut(&mut x_gpu))?;

        gpu.write_buf(&model.buffers[0], bytemuck::cast_slice(&[0u32, n, 0, 0]))?;
        gpu.write_buf(&model.buffers[1], bytemuck::cast_slice(&inputs))?;
        gpu.submit_recorded(model.prefill_chunk.as_ref().unwrap())?;
        let mut x_gpu2 = vec![0f32; n as usize * model.hidden];
        gpu.read_buf(&model.buffers[1], bytemuck::cast_slice_mut(&mut x_gpu2))?;
        let x_gpu_drift = x_gpu.iter().zip(&x_gpu2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        let mut esq = 0.0f64;
        let mut rsq = 0.0f64;
        let mut nans_a = 0usize;
        let mut nans_g = 0usize;
        for (&a, &b) in x_ane.iter().zip(&x_gpu) {
            if !a.is_finite() { nans_a += 1; }
            if !b.is_finite() { nans_g += 1; }
            let d = (a - b) as f64;
            esq += d * d;
            rsq += (b as f64) * (b as f64);
        }
        eprintln!(
            "52L chunk x_out parity: rel_rmse={:.5} nans_ane={nans_a} nans_gpu={nans_g} x_gpu_drift={x_gpu_drift:.6}",
            (esq / rsq.max(1e-12)).sqrt(),
        );
        assert_eq!(nans_a, 0, "ANE chunk x_out non-finite");
        assert_eq!(nans_g, 0, "GPU chunk x_out non-finite");
        assert_eq!(x_gpu_drift, 0.0, "GPU chunk x_out non-deterministic: drift={x_gpu_drift}");
    }
    model.reset();

    // 1. Run GPU+ANE prefill + final logits (twice, verify deterministic!).
    let summarize = |tag: &str, v: &[f32]| {
        let nans = v.iter().filter(|x| !x.is_finite()).count();
        let top = v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let minv = v.iter().copied().fold(f32::INFINITY, f32::min);
        eprintln!("  {tag}: top=({}, {:.4}) min={minv:.4} nonfinite={nans}", top.0, top.1);
    };
    // Helper: run one `model.chunk`-row chunk through 1-chunk `run_chunk_ane` regardless of `ane_units`.
    let run_1c_ane = |m: &mut Glimmer, ids_c: &[u32], capture_draft: bool| -> Result<()> {
        let pos = m.history.len();
        let n = m.chunk;
        let inp = m.embed_tokens(ids_c)?;
        gpu.write_buf(&m.buffers[0], bytemuck::cast_slice(&[pos as u32, n, 0, 0]))?;
        gpu.write_buf(&m.buffers[1], bytemuck::cast_slice(&inp))?;
        m.run_chunk_ane(&gpu, !capture_draft)?;
        m.history.extend_from_slice(ids_c);
        m.oldest = m.oldest.max(m.history.len().saturating_sub(m.swa_ring as usize));
        m.live_saved_logits = None;
        Ok(())
    };
    let c_us = model.chunk as usize;
    let has_draft = model.draft.is_some();
    model.reset();
    let t_ane1 = Instant::now();
    run_1c_ane(&mut model, &prompt[..c_us], false)?;
    let logits_ane1 = model.eval_logits(&gpu, &prompt)?.0;
    let dt_ane1 = t_ane1.elapsed().as_secs_f64();
    summarize("ane1", &logits_ane1);
    model.reset();
    let t_ane = Instant::now();
    run_1c_ane(&mut model, &prompt[..c_us], false)?;
    let logits_ane = model.eval_logits(&gpu, &prompt)?.0;
    let dt_ane = t_ane.elapsed().as_secs_f64();
    summarize("ane2", &logits_ane);
    assert!(
        model.ane_ffn.as_ref().is_some_and(|a| a.is_active()),
        "ANE FFN split retired during eval_logits"
    );

    // 1b. Also verify 2-chunk interleaved ANE (`2 x chunk`) directly vs 2x 1-chunk ANE AND vs GPU-only!
    // Exercise DFlash tap capture (`taps_b` + context encoder) whenever a draft model is loaded.
    let two_n = 2 * c_us;
    let prompt2: Vec<u32> = (0..(two_n + 16))
        .map(|i| 10 + (i % 400) as u32)
        .collect();
    model.reset();
    let t_two_1c = Instant::now();
    run_1c_ane(&mut model, &prompt2[..c_us], has_draft)?;
    run_1c_ane(&mut model, &prompt2[c_us..two_n], has_draft)?;
    let dt_two_1c_2048 = t_two_1c.elapsed().as_secs_f64();
    let logits_two_1c = model.eval_logits(&gpu, &prompt2)?.0;

    model.reset();
    let t_two_ane = Instant::now();
    model.run_two_chunks_ane(&gpu, &prompt2[..two_n], None, has_draft, has_draft)?;
    let dt_two_ane_2048 = t_two_ane.elapsed().as_secs_f64();
    let logits_two_ane = model.eval_logits(&gpu, &prompt2)?.0;
    let drift_2c_vs_1c = logits_two_ane
        .iter()
        .zip(&logits_two_1c)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "2-chunk vs 2x1-chunk ANE: max_abs={drift_2c_vs_1c:.6}  2-chunk={dt_two_ane_2048:.3}s ({:.1} ms/L) vs 2x1-chunk={dt_two_1c_2048:.3}s ({:.1} ms/L)",
        dt_two_ane_2048 * 1000.0 / 52.0,
        dt_two_1c_2048 * 1000.0 / 52.0,
    );
    assert!(
        model.ane_ffn.as_ref().is_some_and(|a| a.is_active()),
        "ANE FFN split retired during run_two_chunks_ane"
    );

    // 2. Compare against GPU-only prefill by retiring ANE (twice, verify deterministic!).
    model.reset();
    model.ane_ffn.as_ref().unwrap().retire("parity reference");
    let t_gpu = Instant::now();
    let logits_gpu = model.eval_logits(&gpu, &prompt)?.0;
    let dt_gpu = t_gpu.elapsed().as_secs_f64();
    summarize("gpu1", &logits_gpu);
    model.reset();
    let logits_gpu2 = model.eval_logits(&gpu, &prompt)?.0;
    summarize("gpu2", &logits_gpu2);
    model.reset();
    let t_two_gpu = Instant::now();
    let logits_two_gpu = model.eval_logits(&gpu, &prompt2)?.0;
    let dt_two_gpu = t_two_gpu.elapsed().as_secs_f64();
    {
        let top_a2 = logits_two_ane.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let top_g2 = logits_two_gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let mut esq2 = 0.0f64;
        let mut rsq2 = 0.0f64;
        for (&a, &b) in logits_two_ane.iter().zip(&logits_two_gpu) {
            let d = (a - b) as f64;
            esq2 += d * d;
            rsq2 += (b as f64) * (b as f64);
        }
        let rel2 = (esq2 / rsq2.max(1e-12)).sqrt();
        eprintln!(
            "2-chunk ANE parity (N={}): top1 ane={} ({:.4}) vs gpu={} ({:.4})  rel_rmse={:.5}  2048-tok ane={:.3}s ({:.1} ms/L) vs gpu2064={:.3}s ({:.2}x)",
            prompt2.len(),
            top_a2.0,
            top_a2.1,
            top_g2.0,
            top_g2.1,
            rel2,
            dt_two_ane_2048,
            dt_two_ane_2048 * 1000.0 / 52.0,
            dt_two_gpu,
            dt_two_gpu / dt_two_ane_2048,
        );
        assert!(logits_two_ane.iter().all(|v| v.is_finite()), "2-chunk ANE logits non-finite");
        assert_eq!(drift_2c_vs_1c, 0.0, "2-chunk ANE diverged from 2x1-chunk ANE: max_abs={drift_2c_vs_1c}");
        assert_eq!(top_a2.0, top_g2.0, "2-chunk ANE top-1 mismatch");
        assert!(rel2 < 0.25, "2-chunk ANE rel_rmse={rel2:.5} too high");
    }
    let ane_drift = logits_ane1.iter().zip(&logits_ane).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let gpu_drift = logits_gpu.iter().zip(&logits_gpu2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("Determinism check: ane_drift={ane_drift:.6} gpu_drift={gpu_drift:.6} ane_dt1={dt_ane1:.3}s ane_dt2={dt_ane:.3}s");

    let top_ane = logits_ane
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let top_gpu = logits_gpu
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let mut esq = 0.0f64;
    let mut rsq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&a, &b) in logits_ane.iter().zip(&logits_gpu) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        esq += (d as f64) * (d as f64);
        rsq += (b as f64) * (b as f64);
    }
    let rel_rmse = (esq / rsq.max(1e-12)).sqrt();
    eprintln!(
        "ANE FFN parity (N={}): top1 ane={} ({:.4}) vs gpu={} ({:.4})  rel_rmse={:.5}  max_abs={:.4}  time ane={:.3}s vs gpu={:.3}s ({:.2}x)",
        prompt.len(),
        top_ane.0,
        top_ane.1,
        top_gpu.0,
        top_gpu.1,
        rel_rmse,
        max_abs,
        dt_ane,
        dt_gpu,
        dt_gpu / dt_ane
    );
    assert!(logits_ane.iter().all(|v| v.is_finite()), "ANE logits non-finite");
    assert_eq!(ane_drift, 0.0, "ANE prefill non-deterministic: drift={ane_drift}");
    assert_eq!(gpu_drift, 0.0, "GPU prefill non-deterministic: drift={gpu_drift}");
    assert_eq!(
        top_ane.0, top_gpu.0,
        "ANE top-1 token {} ({:.4}) != GPU top-1 token {} ({:.4})",
        top_ane.0, top_ane.1, top_gpu.0, top_gpu.1
    );
    assert!(rel_rmse < 0.12, "ANE FFN rel_rmse={rel_rmse:.5} too high");
    Ok(())
}

#[test]
fn parse_chunk_override_respects_slots_and_ctx() {
    assert_eq!(parse_chunk_override(Some("2048"), 262_144, 1), Some(2048));
    assert_eq!(parse_chunk_override(Some("2048"), 262_144, 4), Some(1024));
    assert_eq!(parse_chunk_override(Some("2048"), 1024, 1), Some(1024));
    assert_eq!(parse_chunk_override(Some("2048"), 512, 1), Some(512));
    assert_eq!(parse_chunk_override(Some("2048"), 128, 4), Some(128));
    assert_eq!(parse_chunk_override(Some("1024"), 262_144, 4), Some(1024));
    assert_eq!(parse_chunk_override(Some("999"), 262_144, 1), None);
    assert_eq!(parse_chunk_override(None, 262_144, 1), None);
}

#[test]
fn resolve_chunk_override_prefers_cli_and_validates() {
    // CLI --chunk overrides LUNATIC_GLIMMER_CHUNK.
    assert_eq!(resolve_chunk_override(Some(64), Some("256"), 8192, 1).unwrap(), Some(64));
    // CLI --chunk is clamped for multi-slot and ctx just like the env var.
    assert_eq!(resolve_chunk_override(Some(2048), None, 8192, 4).unwrap(), Some(1024));
    assert_eq!(resolve_chunk_override(Some(512), None, 256, 1).unwrap(), Some(256));
    // Invalid CLI --chunk fails explicitly instead of silently falling back.
    let err = resolve_chunk_override(Some(999), Some("128"), 8192, 1).unwrap_err();
    assert!(err.to_string().contains("--chunk"));
    // Without CLI --chunk, falls back to LUNATIC_GLIMMER_CHUNK.
    assert_eq!(resolve_chunk_override(None, Some("128"), 8192, 1).unwrap(), Some(128));
    assert_eq!(resolve_chunk_override(None, None, 8192, 1).unwrap(), None);
}

fn pack_paged_q8_kv_row(buf: &mut [u8], kv: usize, p_slot: usize, h: usize, k: &[f32; 128], v: &[f32; 128]) {
    let page = p_slot >> 5;
    let pt = p_slot & 31;
    let base = (page * kv + h) * 8320;
    let ka = k.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let va = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let kd_h = f16::from_f32((ka / 127.0).min(65504.0));
    let vd_h = f16::from_f32((va / 127.0).min(65504.0));
    let k_inv = if kd_h.to_f32() > 0.0 { 1.0 / kd_h.to_f32() } else { 0.0 };
    let v_inv = if vd_h.to_f32() > 0.0 { 1.0 / vd_h.to_f32() } else { 0.0 };
    for d in 0..128 {
        let kq = (k[d] * k_inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        let vq = (v[d] * v_inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        buf[base + pt * 128 + d] = kq as u8;
        buf[base + 4096 + d * 32 + pt] = vq as u8;
    }
    buf[base + 8192 + pt * 2..base + 8192 + pt * 2 + 2].copy_from_slice(&kd_h.to_bits().to_le_bytes());
    buf[base + 8256 + pt * 2..base + 8256 + pt * 2 + 2].copy_from_slice(&vd_h.to_bits().to_le_bytes());
}

#[test]
fn kv_paged_q8_write_and_op19_compaction_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let (heads, kv, ring, window) = (32usize, 2usize, 64usize, 0usize);
    let n = 10usize;
    let pos0 = 58usize; // straddles ring=64 wrap (slots 58..63, 0..3)
    let page_bytes = 8320usize;
    let cache_bytes = (ring / 32) * kv * page_bytes;

    // 1. Single-slot OP 2 (KV_Q8=1, KV_PAGED=1) with normal + zero-vector tokens, verify exact bytes & OP 3 readback.
    let mut q_in = vec![0f32; n * heads * 128];
    let mut k_in = vec![0f32; n * kv * 128];
    let mut v_in = vec![0f32; n * kv * 128];
    let mut gate_in = vec![0f32; n * heads * 128];
    for t in 0..n {
        for h in 0..heads {
            for d in 0..128 {
                q_in[(t * heads + h) * 128 + d] = ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.1;
                gate_in[(t * heads + h) * 128 + d] = ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
            }
        }
        for h in 0..kv {
            for d in 0..128 {
                if t == 3 && h == 1 {
                    // Explicit zero-scale edge case
                    k_in[(t * kv + h) * 128 + d] = 0.0;
                    v_in[(t * kv + h) * 128 + d] = 0.0;
                } else {
                    k_in[(t * kv + h) * 128 + d] = ((t * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * 1.4;
                    v_in[(t * kv + h) * 128 + d] = ((t * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.3;
                }
            }
        }
    }
    let ones_w = upload(&gpu, &vec![1.0f32; 128])?;
    let inv_freq = upload(&gpu, &vec![0.0f32; 64])?;
    let q_buf = upload(&gpu, &q_in)?;
    let k_buf = upload(&gpu, &k_in)?;
    let v_buf = upload(&gpu, &v_in)?;
    let gate_buf = upload(&gpu, &gate_in)?;
    let cache_buf = upload(&gpu, &vec![0xAAu8; cache_bytes])?;
    let out_buf = gpu.alloc((n * heads * 128 * 4) as u64)?;
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let eps = 1e-6f32;
    let params = [heads as u32, kv as u32, ring as u32, window as u32, eps.to_bits(), 0, 0, 0];
    let p2 = pipeline_with_kv_opts(
        &gpu, 2, 0, &[&q_buf, &k_buf, &v_buf, &ones_w, &ones_w, &cache_buf, &inv_freq, &frame_buf],
        true, false, true,
    )?;
    let p3 = pipeline_with_kv_opts(
        &gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_buf, &frame_buf],
        true, false, true,
    )?;
    let mut fwords = vec![0u32; FRAME_WORDS as usize];
    fwords[0] = pos0 as u32;
    fwords[1] = n as u32;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
    gpu.run_items(
        &[Item::Dispatch2(&p2, bytemuck::cast_slice(&params), (heads + kv) as u32, n as u32, true)],
        1,
    )?;
    let mut got_cache = vec![0u8; cache_bytes];
    gpu.read_buf(&cache_buf, &mut got_cache)?;

    // Verify exact paged INT8 bytes written by OP 2 against CPU quantization after RMSNorm.
    let mut exp_cache = vec![0xAAu8; cache_bytes];
    for t in 0..n {
        let p_slot = (pos0 + t) % ring;
        for h in 0..kv {
            let mut kn = [0f32; 128];
            let mut vn = [0f32; 128];
            let mut ss = 0f32;
            for d in 0..128 {
                let x = k_in[(t * kv + h) * 128 + d];
                ss += x * x;
                vn[d] = v_in[(t * kv + h) * 128 + d];
            }
            let r = 1.0 / (ss / 128.0 + eps).sqrt();
            for d in 0..128 {
                kn[d] = k_in[(t * kv + h) * 128 + d] * r;
            }
            pack_paged_q8_kv_row(&mut exp_cache, kv, p_slot, h, &kn, &vn);
        }
    }
    for t in 0..n {
        let p_slot = (pos0 + t) % ring;
        let page = p_slot >> 5;
        let pt = p_slot & 31;
        for h in 0..kv {
            let base = (page * kv + h) * page_bytes;
            let kd_got = f16::from_bits(u16::from_le_bytes([got_cache[base + 8192 + pt * 2], got_cache[base + 8192 + pt * 2 + 1]])).to_f32();
            let kd_exp = f16::from_bits(u16::from_le_bytes([exp_cache[base + 8192 + pt * 2], exp_cache[base + 8192 + pt * 2 + 1]])).to_f32();
            let vd_got = f16::from_bits(u16::from_le_bytes([got_cache[base + 8256 + pt * 2], got_cache[base + 8256 + pt * 2 + 1]])).to_f32();
            let vd_exp = f16::from_bits(u16::from_le_bytes([exp_cache[base + 8256 + pt * 2], exp_cache[base + 8256 + pt * 2 + 1]])).to_f32();
            assert!((kd_got - kd_exp).abs() <= 1e-3, "OP 2 K_scale mismatch t={t} h={h}: got={kd_got} exp={kd_exp}");
            assert!((vd_got - vd_exp).abs() <= 1e-3, "OP 2 V_scale mismatch t={t} h={h}: got={vd_got} exp={vd_exp}");
            for d in 0..128 {
                let kg = got_cache[base + pt * 128 + d] as i8;
                let ke = exp_cache[base + pt * 128 + d] as i8;
                let vg = got_cache[base + 4096 + d * 32 + pt] as i8;
                let ve = exp_cache[base + 4096 + d * 32 + pt] as i8;
                assert!((kg as i32 - ke as i32).abs() <= 1, "OP 2 K_i8 mismatch t={t} h={h} d={d}: got={kg} exp={ke}");
                assert!((vg as i32 - ve as i32).abs() <= 1, "OP 2 V_i8 mismatch t={t} h={h} d={d}: got={vg} exp={ve}");
            }
        }
    }

    // Also check OP 3 reads paged INT8 KV cleanly (use pos0=0 so causal range [0..n) is populated).
    gpu.write_buf(&q_buf, bytemuck::cast_slice(&q_in))?;
    fwords[0] = 0;
    fwords[1] = n as u32;
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
    gpu.run_items(
        &[
            Item::Dispatch2(&p2, bytemuck::cast_slice(&params), (heads + kv) as u32, n as u32, true),
            Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true),
        ],
        1,
    )?;
    let mut out_gpu = vec![0f32; n * heads * 128];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut out_gpu))?;
    assert!(out_gpu.iter().all(|v| v.is_finite()), "OP 3 paged INT8 produced non-finite output");
    // Verify token 3 with h=1 (zero K/V) and normal tokens against CPU reference on dequantized cache.
    let mut q_norm = vec![0f32; n * heads * 128];
    gpu.read_buf(&q_buf, bytemuck::cast_slice_mut(&mut q_norm))?;
    gpu.read_buf(&cache_buf, &mut got_cache)?;
    let mut max_op3_err = 0f32;
    for t in 0..n {
        for qh in 0..heads {
            let kvh = qh / (heads / kv);
            let mut scores = vec![0f32; t + 1];
            let mut hi = f32::NEG_INFINITY;
            for j in 0..=t {
                let base = ((j >> 5) * kv + kvh) * page_bytes;
                let pt = j & 31;
                let kd = f16::from_bits(u16::from_le_bytes([got_cache[base + 8192 + pt * 2], got_cache[base + 8192 + pt * 2 + 1]])).to_f32();
                let mut dot = 0f32;
                for d in 0..128 {
                    let qv = q_norm[(t * heads + qh) * 128 + d];
                    let kv_f = (got_cache[base + pt * 128 + d] as i8) as f32 * kd;
                    dot += qv * kv_f;
                }
                scores[j] = dot / (128f32).sqrt();
                hi = hi.max(scores[j]);
            }
            let mut sum = 0f32;
            let mut acc = [0f32; 128];
            for j in 0..=t {
                let w = (scores[j] - hi).exp();
                sum += w;
                let base = ((j >> 5) * kv + kvh) * page_bytes;
                let pt = j & 31;
                let vd = f16::from_bits(u16::from_le_bytes([got_cache[base + 8256 + pt * 2], got_cache[base + 8256 + pt * 2 + 1]])).to_f32();
                for d in 0..128 {
                    let vv_f = (got_cache[base + 4096 + d * 32 + pt] as i8) as f32 * vd;
                    acc[d] += w * vv_f;
                }
            }
            for d in 0..128 {
                let g_val = gate_in[(t * heads + qh) * 128 + d];
                let exp = (acc[d] / sum) / (1.0 + (-g_val).exp());
                let got = out_gpu[(t * heads + qh) * 128 + d];
                max_op3_err = max_op3_err.max((exp - got).abs());
            }
        }
    }
    assert!(max_op3_err < 1e-4, "OP 3 paged INT8 vs CPU ref max_err={max_op3_err}");

    // 2. OP 19 (KV_Q8=1, KV_PAGED=1) single-slot & multi-slot compaction across ring wrap!
    let mut comp_init = vec![0u8; cache_bytes];
    for slot in 0..ring {
        for h in 0..kv {
            let mut kv_arr = [0f32; 128];
            let mut vv_arr = [0f32; 128];
            for d in 0..128 {
                kv_arr[d] = ((slot * 37 + h * 19 + d) as f32 * 0.09).sin() * (0.5 + (slot % 7) as f32 * 0.2);
                vv_arr[d] = ((slot * 41 + h * 23 + d) as f32 * 0.11).cos() * (0.4 + (slot % 5) as f32 * 0.3);
            }
            pack_paged_q8_kv_row(&mut comp_init, kv, slot, h, &kv_arr, &vv_arr);
        }
    }
    let comp_buf = upload(&gpu, &comp_init)?;
    let p19 = pipeline_with_kv_opts(&gpu, 19, 0, &[&comp_buf, &frame_buf], true, false, true)?;
    let start = 60usize; // wraps across 64 -> slots 60,61,62,63,0,1,2,3,4,5
    let path = [0usize, 1, 3, 4, 7, 9];
    let mut f19 = vec![0u32; FRAME_WORDS as usize];
    f19[0] = start as u32;
    f19[1] = path.len() as u32;
    f19[2] = 0; // kv_base
    f19[3] = ring as u32;
    for (r, &src) in path.iter().enumerate() {
        f19[8 + r] = src as u32;
    }
    gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f19))?;
    let p19_params = [256u32, kv as u32, ring as u32, 1u32, 0, 0, 0, 0];
    gpu.run_items(&[Item::Dispatch2(&p19, bytemuck::cast_slice(&p19_params), 1, 1, true)], 1)?;
    let mut comp_got = vec![0u8; cache_bytes];
    gpu.read_buf(&comp_buf, &mut comp_got)?;

    for (r, &src) in path.iter().enumerate() {
        let src_slot = (start + src) % ring;
        let dst_slot = (start + r) % ring;
        let (sp, st) = (src_slot >> 5, src_slot & 31);
        let (dp, dt) = (dst_slot >> 5, dst_slot & 31);
        for h in 0..kv {
            let sb = (sp * kv + h) * page_bytes;
            let db = (dp * kv + h) * page_bytes;
            assert_eq!(
                &comp_got[db + dt * 128..db + (dt + 1) * 128],
                &comp_init[sb + st * 128..sb + (st + 1) * 128],
                "OP 19 K_i8 mismatch at r={r} src={src} h={h}"
            );
            for d in 0..128 {
                assert_eq!(
                    comp_got[db + 4096 + d * 32 + dt],
                    comp_init[sb + 4096 + d * 32 + st],
                    "OP 19 V_i8 mismatch at r={r} src={src} h={h} d={d}"
                );
            }
            assert_eq!(
                &comp_got[db + 8192 + dt * 2..db + 8192 + dt * 2 + 2],
                &comp_init[sb + 8192 + st * 2..sb + 8192 + st * 2 + 2],
                "OP 19 K_scale mismatch at r={r} src={src} h={h}"
            );
            assert_eq!(
                &comp_got[db + 8256 + dt * 2..db + 8256 + dt * 2 + 2],
                &comp_init[sb + 8256 + st * 2..sb + 8256 + st * 2 + 2],
                "OP 19 V_scale mismatch at r={r} src={src} h={h}"
            );
        }
    }

    // 3. Multi-slot OP 2 (BATCH_META) + multi-slot OP 19 (0xFFFFFFFF) with non-zero kv_base & ring wrap!
    {
        let total_rows = 2 * ring; // 2 slots x 64 rows each (slot 0 base=0, slot 1 base=64)
        let m_bytes = (total_rows / 32) * kv * page_bytes;
        let bmeta_buf = gpu.alloc((batch::BATCH_META_WORDS as u64) * 4)?;
        let m_cache = upload(&gpu, &vec![0u8; m_bytes])?;
        let mn = 6usize; // 3 rows slot 0 (phys 62,63,0 wrap) + 3 rows slot 1 (phys 29,30,31)
        let mut mq = vec![0f32; mn * heads * 128];
        let mut mk = vec![0f32; mn * kv * 128];
        let mut mv = vec![0f32; mn * kv * 128];
        for t in 0..mn {
            for h in 0..kv {
                for d in 0..128 {
                    mk[(t * kv + h) * 128 + d] = ((t * 23 + h * 17 + d * 3) as f32 * 0.11).sin() * 2.0;
                    mv[(t * kv + h) * 128 + d] = ((t * 19 + h * 29 + d * 5) as f32 * 0.09).cos() * 1.5;
                }
            }
            for h in 0..heads {
                for d in 0..128 {
                    mq[(t * heads + h) * 128 + d] = ((t * 7 + h * 5 + d) as f32 * 0.07).sin();
                }
            }
        }
        let mq_buf = upload(&gpu, &mq)?;
        let mk_buf = upload(&gpu, &mk)?;
        let mv_buf = upload(&gpu, &mv)?;
        let mrows = [
            batch::BatchRow { pos: 62, phys_rel: 62, swa_base: 0, glob_base: 0 },
            batch::BatchRow { pos: 63, phys_rel: 63, swa_base: 0, glob_base: 0 },
            batch::BatchRow { pos: 64, phys_rel: 0, swa_base: 0, glob_base: 0 },
            batch::BatchRow { pos: 29, phys_rel: 29, swa_base: ring as u32, glob_base: ring as u32 },
            batch::BatchRow { pos: 30, phys_rel: 30, swa_base: ring as u32, glob_base: ring as u32 },
            batch::BatchRow { pos: 31, phys_rel: 31, swa_base: ring as u32, glob_base: ring as u32 },
        ];
        let mut bmeta = vec![0u32; batch::BATCH_META_WORDS as usize];
        let r_u32: &[u32] = bytemuck::cast_slice(&mrows);
        bmeta[..r_u32.len()].copy_from_slice(r_u32);
        gpu.write_buf(&bmeta_buf, bytemuck::cast_slice(&bmeta))?;
        let mut fm = vec![0u32; FRAME_WORDS as usize];
        fm[0] = 0;
        fm[1] = mn as u32;
        fm[2] = 0;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fm))?;
        let p2_bat = pipeline_with_kv_opts(
            &gpu,
            2,
            0,
            &[&mq_buf, &mk_buf, &mv_buf, &ones_w, &ones_w, &m_cache, &inv_freq, &frame_buf, &bmeta_buf],
            true,
            true,
            true,
        )?;
        let p2_bpar = [heads as u32, kv as u32, ring as u32, 0, f32::to_bits(1e-6), 0, 0, 0];
        gpu.run_items(&[Item::Dispatch2(&p2_bat, bytemuck::cast_slice(&p2_bpar), (heads + kv) as u32, mn as u32, true)], 1)?;
        let mut m_got = vec![0u8; m_bytes];
        gpu.read_buf(&m_cache, &mut m_got)?;
        for (t, br) in mrows.iter().enumerate() {
            let abs_slot = (br.glob_base + br.phys_rel) as usize;
            let (pg, pt) = (abs_slot >> 5, abs_slot & 31);
            for h in 0..kv {
                let mut k_slice = &mk[(t * kv + h) * 128..(t * kv + h + 1) * 128];
                let mut rms_k = (k_slice.iter().map(|x| x * x).sum::<f32>() / 128.0 + 1e-6).sqrt();
                let mut k_norm = [0f32; 128];
                for d in 0..128 {
                    k_norm[d] = k_slice[d] / rms_k;
                }
                let _ = (&mut k_slice, &mut rms_k);
                let mut v_arr = [0f32; 128];
                v_arr.copy_from_slice(&mv[(t * kv + h) * 128..(t * kv + h + 1) * 128]);
                let mut exp_page = vec![0u8; page_bytes];
                pack_paged_q8_kv_row(&mut exp_page, 1, pt, 0, &k_norm, &v_arr);
                let got_base = (pg * kv + h) * page_bytes;
                let max_k_diff = (0..128)
                    .map(|d| (m_got[got_base + pt * 128 + d] as i8 - exp_page[pt * 128 + d] as i8).abs())
                    .max()
                    .unwrap();
                let max_v_diff = (0..128)
                    .map(|d| (m_got[got_base + 4096 + d * 32 + pt] as i8 - exp_page[4096 + d * 32 + pt] as i8).abs())
                    .max()
                    .unwrap();
                assert!(max_k_diff <= 1 && max_v_diff <= 1, "Multi-slot OP 2 paged INT8 mismatch at t={t} h={h}: k={max_k_diff} v={max_v_diff}");
            }
        }

        // Multi-slot OP 19 (0xFFFFFFFF): compact 2 slots simultaneously with distinct kv_base & ring wrap!
        let mut mcomp_init = vec![0u8; m_bytes];
        for slot in 0..total_rows {
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                for d in 0..128 {
                    kv_arr[d] = ((slot * 31 + h * 13 + d) as f32 * 0.07).sin() * (0.6 + (slot % 5) as f32 * 0.2);
                    vv_arr[d] = ((slot * 29 + h * 17 + d) as f32 * 0.13).cos() * (0.5 + (slot % 7) as f32 * 0.15);
                }
                pack_paged_q8_kv_row(&mut mcomp_init, kv, slot, h, &kv_arr, &vv_arr);
            }
        }
        let mcomp_buf = upload(&gpu, &mcomp_init)?;
        let p19_m = pipeline_with_kv_opts(&gpu, 19, 0, &[&mcomp_buf, &frame_buf], true, false, true)?;
        let specs: [(usize, usize, &[usize]); 2] = [
            (0, 61, &[0, 2, 4, 5]),       // slot 0 wraps across 64
            (ring, 30, &[0, 1, 3, 6]),    // slot 1 crosses page 0 -> page 1 inside base=64
        ];
        let mut f19m = vec![0u32; FRAME_WORDS as usize];
        f19m[0] = 0xFFFF_FFFF;
        f19m[1] = specs.len() as u32;
        for (si, &(base, st, pth)) in specs.iter().enumerate() {
            let off = 8 + si * 24;
            f19m[off] = st as u32;
            f19m[off + 1] = pth.len() as u32;
            f19m[off + 2] = base as u32;
            f19m[off + 3] = ring as u32;
            f19m[off + 4] = base as u32;
            f19m[off + 5] = ring as u32;
            for (r, &src) in pth.iter().enumerate() {
                f19m[off + 6 + r] = src as u32;
            }
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f19m))?;
        let p19m_par = [256u32, kv as u32, ring as u32, 1u32, 0, 0, 0, 0];
        gpu.run_items(&[Item::Dispatch2(&p19_m, bytemuck::cast_slice(&p19m_par), 1, specs.len() as u32, true)], 1)?;
        let mut mcomp_got = vec![0u8; m_bytes];
        gpu.read_buf(&mcomp_buf, &mut mcomp_got)?;
        for &(base, st, pth) in &specs {
            for (r, &src) in pth.iter().enumerate() {
                let src_slot = base + (st + src) % ring;
                let dst_slot = base + (st + r) % ring;
                let (sp, spt) = (src_slot >> 5, src_slot & 31);
                let (dp, dpt) = (dst_slot >> 5, dst_slot & 31);
                for h in 0..kv {
                    let sb = (sp * kv + h) * page_bytes;
                    let db = (dp * kv + h) * page_bytes;
                    assert_eq!(
                        &mcomp_got[db + dpt * 128..db + (dpt + 1) * 128],
                        &mcomp_init[sb + spt * 128..sb + (spt + 1) * 128],
                        "Multi-slot OP 19 K_i8 mismatch base={base} r={r} h={h}"
                    );
                    for d in 0..128 {
                        assert_eq!(
                            mcomp_got[db + 4096 + d * 32 + dpt],
                            mcomp_init[sb + 4096 + d * 32 + spt],
                            "Multi-slot OP 19 V_i8 mismatch base={base} r={r} h={h} d={d}"
                        );
                    }
                    assert_eq!(
                        &mcomp_got[db + 8192 + dpt * 2..db + 8192 + dpt * 2 + 2],
                        &mcomp_init[sb + 8192 + spt * 2..sb + 8192 + spt * 2 + 2],
                        "Multi-slot OP 19 K_scale mismatch base={base} r={r} h={h}"
                    );
                    assert_eq!(
                        &mcomp_got[db + 8256 + dpt * 2..db + 8256 + dpt * 2 + 2],
                        &mcomp_init[sb + 8256 + spt * 2..sb + 8256 + spt * 2 + 2],
                        "Multi-slot OP 19 V_scale mismatch base={base} r={r} h={h}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn attn_nax_kv_paged_q8_op0_op2_op3_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let (heads, kv) = (32usize, 2usize);
    let page_bytes = 8320usize;
    let frame_buf = gpu.alloc((FRAME_WORDS * 4) as u64)?;
    let p_out = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 128 * 4)?;
    let p_stats = gpu.alloc((attn_nax::MAX_PARTIAL_SLOTS as u64) * (heads as u64) * 8)?;
    let batch_meta_buf = gpu.alloc((batch::BATCH_META_WORDS * 4) as u64)?;

    // 1. Causal ATTN_OP==0 (n=1 short/split, n=16, n=130) & ATTN_OP==2 (n=261, n=300, n=1024)
    //    across Global & SWA, spiky scores triggering lazy-ref raise, zero/extreme V scales, and NaN-poisoned pages.
    for &(ring, window, pos0, max_n, split_kv) in &[
        (512usize, 0usize, 17usize, 1usize, false),
        (512usize, 0usize, 300usize, 1usize, true),
        (2048usize, 0usize, 17usize, 261usize, false),
        (2048usize, 0usize, 0usize, 1024usize, false),
        (3072usize, 2048usize, 2060usize, 130usize, false),
        (3072usize, 2048usize, 2060usize, 300usize, false),
        (3072usize, 2048usize, 2100usize, 1usize, true),
    ] {
        let is_local = window != 0;
        let total = pos0 + max_n;
        // Poison all bytes with 0xFF (FP16 NaN in scale region!) so any out-of-bounds read produces NaN.
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        let start_p = total.saturating_sub(ring);
        for phys in start_p..total {
            let (amp, bias) = if phys % 193 == 191 {
                (2.0f32, 3.0f32)
            } else if phys % 47 == 41 {
                (1.5f32, 1.5f32)
            } else {
                (0.8f32, 0.0f32)
            };
            let p_slot = phys % ring;
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                if phys % 89 == 13 && h == 0 {
                    // All-zero V edge case (v_scale == 0.0)
                    for d in 0..128 {
                        kv_arr[d] = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * amp + bias;
                    }
                } else {
                    for d in 0..128 {
                        kv_arr[d] = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * amp + bias;
                        vv_arr[d] = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.2;
                    }
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, p_slot, h, &kv_arr, &vv_arr);
            }
        }
        let mut q_all = vec![0f32; max_n * heads * 128];
        let mut gate_all = vec![0f32; max_n * heads * 128];
        for t in 0..max_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_all[(t * heads + h) * 128 + d] =
                        ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.2 + 1.0;
                    gate_all[(t * heads + h) * 128 + d] =
                        ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((max_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(
            &gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf,
            true, true, is_local,
        )?;
        assert!(nax.supports_segmented(), "paged INT8 TargetAttnNax must support segmented mode");
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = pos0 as u32;
        fwords[1] = max_n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        gpu.run_items(&[Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, max_n as u32, true)], 1)?;
        let mut r = vec![0f32; max_n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;

        let mut g_prev: Option<Vec<f32>> = None;
        for rep in 0..2 {
            let mut nax_items = Vec::new();
            nax.push_items(&params, max_n as u32, AttnMode::Causal, split_kv, true, &mut nax_items);
            gpu.run_items(&nax_items, 1)?;
            let mut g = vec![0f32; max_n * heads * 128];
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let drift = g_prev.as_ref().map_or(0.0f32, |p| p.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
            assert!(
                g.iter().all(|v| v.is_finite()) && max_err < 2.5e-2 && drift == 0.0,
                "KV_PAGED=1 KV_Q8=1 causal ring={ring} win={window} pos0={pos0} n={max_n} split={split_kv} rep={rep}: max_err={max_err} drift={drift}"
            );
            g_prev = Some(g);
        }
    }

    // 2. Segmented mode (f.flags=1) permutation invariance (BAT = 0.00000000) on paged INT8!
    {
        let (ring, window, prefix_len) = (256usize, 0usize, 70usize);
        let seg_a = 5usize;
        let seg_b = 7usize;
        let total_suf = seg_a + seg_b;
        let mut cache_ab = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        let mut cache_ba = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        let make_kv = |id: usize, h: usize| -> ([f32; 128], [f32; 128]) {
            let mut k = [0f32; 128];
            let mut v = [0f32; 128];
            for d in 0..128 {
                k[d] = ((id * 19 + h * 31 + d * 3) as f32 * 0.13).sin();
                v[d] = ((id * 23 + h * 17 + d * 5) as f32 * 0.17).cos();
            }
            (k, v)
        };
        for p in 0..prefix_len {
            for h in 0..kv {
                let (k, v) = make_kv(p, h);
                pack_paged_q8_kv_row(&mut cache_ab, kv, p, h, &k, &v);
                pack_paged_q8_kv_row(&mut cache_ba, kv, p, h, &k, &v);
            }
        }
        for i in 0..seg_a {
            for h in 0..kv {
                let (k, v) = make_kv(1000 + i, h);
                pack_paged_q8_kv_row(&mut cache_ab, kv, prefix_len + i, h, &k, &v);
                pack_paged_q8_kv_row(&mut cache_ba, kv, prefix_len + seg_b + i, h, &k, &v);
            }
        }
        for i in 0..seg_b {
            for h in 0..kv {
                let (k, v) = make_kv(2000 + i, h);
                pack_paged_q8_kv_row(&mut cache_ab, kv, prefix_len + seg_a + i, h, &k, &v);
                pack_paged_q8_kv_row(&mut cache_ba, kv, prefix_len + i, h, &k, &v);
            }
        }
        let make_q_row = |id: usize| -> Vec<f32> {
            (0..heads * 128).map(|i| ((id * 11 + i) as f32 * 0.09).sin()).collect()
        };
        let mut q_ab = Vec::new();
        let mut q_ba = Vec::new();
        for i in 0..seg_a { q_ab.extend(make_q_row(1000 + i)); }
        for i in 0..seg_b { q_ab.extend(make_q_row(2000 + i)); }
        for i in 0..seg_b { q_ba.extend(make_q_row(2000 + i)); }
        for i in 0..seg_a { q_ba.extend(make_q_row(1000 + i)); }
        let gate_seg = vec![0.3f32; total_suf * heads * 128];
        let gate_buf = upload(&gpu, &gate_seg)?;
        let run_seg = |q_data: &[f32], cache_data: &[u8], first_len: usize, second_len: usize| -> Result<Vec<f32>> {
            let qb = upload(&gpu, q_data)?;
            let cb = upload(&gpu, cache_data)?;
            let ob = gpu.alloc((total_suf * heads * 128 * 4) as u64)?;
            let nax = attn_nax::TargetAttnNax::new(&gpu, &qb, &cb, &gate_buf, &ob, &p_out, &p_stats, &frame_buf, true, true, false)?;
            let mut fw = vec![0u32; FRAME_WORDS as usize];
            fw[0] = prefix_len as u32;
            fw[1] = total_suf as u32;
            fw[2] = 1; // Segmented
            for i in 0..first_len {
                fw[8 + i] = (prefix_len + i) as u32;
                fw[264 + i] = 0;
            }
            for i in 0..second_len {
                fw[8 + first_len + i] = (prefix_len + i) as u32;
                fw[264 + first_len + i] = first_len as u32;
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fw))?;
            let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];
            let mut items = Vec::new();
            nax.push_items(&params, total_suf as u32, AttnMode::Segmented, false, true, &mut items);
            gpu.run_items(&items, 1)?;
            let mut out = vec![0f32; total_suf * heads * 128];
            gpu.read_buf(&ob, bytemuck::cast_slice_mut(&mut out))?;
            Ok(out)
        };
        let out_ab = run_seg(&q_ab, &cache_ab, seg_a, seg_b)?;
        let out_ba = run_seg(&q_ba, &cache_ba, seg_b, seg_a)?;
        let row_len = heads * 128;
        let bat_a = out_ab[..seg_a * row_len].iter().zip(&out_ba[seg_b * row_len..]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let bat_b = out_ab[seg_a * row_len..].iter().zip(&out_ba[..seg_b * row_len]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(bat_a, 0.0, "Segmented paged INT8 BAT A != 0: {bat_a}");
        assert_eq!(bat_b, 0.0, "Segmented paged INT8 BAT B != 0: {bat_b}");
    }

    // 3. ATTN_OP==3 single-slot & multi-slot batched Tree verify (Global, 16-node tree, slot_pos = 0, 17, 200)
    let tree_n = 16usize;
    let parents: [i32; 16] = [-1, 0, 1, 2, 1, 4, 2, 6, 0, 8, 9, 4, 5, 3, 7, 10];
    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    for k in 0..tree_n {
        if parents[k] < 0 {
            depths[k] = 0;
            anc_masks[k] = 1u32 << k;
        } else {
            let p = parents[k] as usize;
            depths[k] = depths[p] + 1;
            anc_masks[k] = anc_masks[p] | (1u32 << k);
        }
    }
    let ring = 512usize;
    for &slot_pos in &[0usize, 17usize, 200usize] {
        let total = slot_pos + tree_n;
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        for phys in 0..total {
            let (amp, bias) = if phys % 67 == 61 { (2.2f32, 3.0f32) } else { (0.8f32, 0.0f32) };
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                for d in 0..128 {
                    kv_arr[d] = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * amp + bias;
                    vv_arr[d] = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * 1.1;
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, phys, h, &kv_arr, &vv_arr);
            }
        }
        let mut q_all = vec![0f32; tree_n * heads * 128];
        let mut gate_all = vec![0f32; tree_n * heads * 128];
        for t in 0..tree_n {
            for h in 0..heads {
                for d in 0..128 {
                    q_all[(t * heads + h) * 128 + d] = ((t * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.2 + 0.8;
                    gate_all[(t * heads + h) * 128 + d] = ((t * 5 + h * 3 + d) as f32 * 0.07).cos();
                }
            }
        }
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, 0u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(
            &gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf,
            true, true, false,
        )?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = slot_pos as u32;
        fwords[1] = tree_n as u32;
        fwords[2] = 2;
        for k in 0..tree_n {
            fwords[8 + k] = slot_pos as u32 + depths[k];
            fwords[264 + k] = anc_masks[k];
        }
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, tree_n as u32, true)];
        nax.push_items(&params, tree_n as u32, AttnMode::Tree, false, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; tree_n * heads * 128];
        let mut g = vec![0f32; tree_n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
        let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_err < 2.5e-2,
            "ATTN_OP==3 paged INT8 single-slot tree pos={slot_pos}: max_err={max_err}"
        );

        // Also test ATTN_OP==3 in Causal mode (f.flags=0, n=8) — exercised by recorded verify_cmds on linear prefixes!
        if slot_pos > 0 {
            let cn = 8usize;
            let mut f_c = vec![0u32; FRAME_WORDS as usize];
            f_c[0] = slot_pos as u32;
            f_c[1] = cn as u32;
            f_c[2] = 0; // Causal
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&f_c))?;
            let mut citems = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, cn as u32, true)];
            // Push Tree mode so TargetAttnNax dispatches verify_split1 (ATTN_OP==3) while frame has flags=0!
            nax.push_items(&params, cn as u32, AttnMode::Tree, false, true, &mut citems);
            gpu.run_items(&citems, 1)?;
            let mut rc = vec![0f32; cn * heads * 128];
            let mut gc = vec![0f32; cn * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut rc))?;
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut gc))?;
            let cerr = rc.iter().zip(&gc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                gc.iter().all(|v| v.is_finite()) && cerr < 2.5e-2,
                "ATTN_OP==3 paged INT8 causal pos={slot_pos} n={cn}: max_err={cerr}"
            );
        }
    }

    // Multi-slot ATTN_BATCHED=1 ATTN_OP==3 Global (glob_base = 0 and 256, pos = 17 and 200).
    {
        let slot_bases = [0usize, 256usize];
        let slot_poss = [17usize, 200usize];
        let total_cache_rows = 512usize;
        let mut cache_raw = vec![0xFFu8; (total_cache_rows / 32) * kv * page_bytes];
        let mut q_bat = vec![0f32; 2 * tree_n * heads * 128];
        let mut gate_bat = vec![0f32; 2 * tree_n * heads * 128];
        for si in 0..2 {
            let base_row = slot_bases[si];
            let spos = slot_poss[si];
            for phys in 0..(spos + tree_n) {
                let abs_row = base_row + phys;
                let (amp, bias) = if phys % 67 == 61 { (2.0f32, 2.8f32) } else { (0.8f32, 0.0f32) };
                for h in 0..kv {
                    let mut kv_arr = [0f32; 128];
                    let mut vv_arr = [0f32; 128];
                    for d in 0..128 {
                        kv_arr[d] = ((abs_row * 19 + h * 29 + d * 3) as f32 * 0.13).sin() * amp + bias;
                        vv_arr[d] = ((abs_row * 23 + h * 11 + d * 5) as f32 * 0.17).cos() * 1.1;
                    }
                    pack_paged_q8_kv_row(&mut cache_raw, kv, abs_row, h, &kv_arr, &vv_arr);
                }
            }
            for t in 0..tree_n {
                let row = si * tree_n + t;
                for h in 0..heads {
                    for d in 0..128 {
                        q_bat[(row * heads + h) * 128 + d] = ((row * 13 + h * 7 + d) as f32 * 0.11).sin() * 1.1 + 0.7;
                        gate_bat[(row * heads + h) * 128 + d] = ((row * 5 + h * 3 + d) as f32 * 0.07).cos();
                    }
                }
            }
        }
        let q_buf = upload(&gpu, &q_bat)?;
        let gate_buf = upload(&gpu, &gate_bat)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_bat = gpu.alloc((2 * tree_n * heads * 128 * 4) as u64)?;
        let nax_bat = attn_nax::TargetAttnNaxBatch::new(
            &gpu, &q_buf, &cache_buf, &gate_buf, &out_bat, &p_out, &p_stats, &frame_buf, &batch_meta_buf,
            true, true, false,
        )?;
        let mut rows = Vec::new();
        let mut ancs = Vec::new();
        let mut tiles = Vec::new();
        for si in 0..2 {
            let row0 = (si * tree_n) as u32;
            let spos = slot_poss[si] as u32;
            let gbase = slot_bases[si] as u32;
            for k in 0..tree_n {
                rows.push(batch::BatchRow { pos: spos + depths[k], phys_rel: spos + k as u32, swa_base: 0, glob_base: gbase });
                ancs.push(anc_masks[k]);
            }
            for local in (0..tree_n).step_by(2) {
                tiles.push(batch::BatchTile {
                    row0: row0 + local as u32,
                    tile_n: 2,
                    slot_pos: spos,
                    slot_row0: row0,
                    slot_n: tree_n as u32,
                    swa_base: 0,
                    glob_base: gbase,
                    flags: 2,
                });
            }
        }
        let mut bmeta = vec![0u32; batch::BATCH_META_WORDS as usize];
        let r_u32: &[u32] = bytemuck::cast_slice(&rows);
        let t_u32: &[u32] = bytemuck::cast_slice(&tiles);
        bmeta[..r_u32.len()].copy_from_slice(r_u32);
        bmeta[4096..4096 + ancs.len()].copy_from_slice(&ancs);
        bmeta[5120..5120 + t_u32.len()].copy_from_slice(t_u32);
        gpu.write_buf(&batch_meta_buf, bytemuck::cast_slice(&bmeta))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, (2 * tree_n) as u32, 0, 0]))?;
        let params_b = [heads as u32, kv as u32, total_cache_rows as u32, 0u32, 0, 0, 0, 0];
        let mut bitems = Vec::new();
        nax_bat.push_verify(&params_b, tiles.len() as u32, (2 * tree_n) as u32, true, &mut bitems);
        gpu.run_items(&bitems, 1)?;
        let mut got_bat = vec![0f32; 2 * tree_n * heads * 128];
        gpu.read_buf(&out_bat, bytemuck::cast_slice_mut(&mut got_bat))?;

        for si in 0..2 {
            let base_row = slot_bases[si];
            let spos = slot_poss[si];
            let slice_pages = (spos + tree_n).div_ceil(32);
            let start_page = base_row >> 5;
            let sub_cache = upload(&gpu, &cache_raw[start_page * kv * page_bytes..(start_page + slice_pages) * kv * page_bytes])?;
            let sub_q = upload(&gpu, &q_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128])?;
            let sub_g = upload(&gpu, &gate_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128])?;
            let out_ref = gpu.alloc((tree_n * heads * 128 * 4) as u64)?;
            let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&sub_q, &sub_cache, &sub_g, &out_ref, &frame_buf], true, false, true)?;
            let mut fwords = vec![0u32; FRAME_WORDS as usize];
            fwords[0] = spos as u32;
            fwords[1] = tree_n as u32;
            fwords[2] = 2;
            for k in 0..tree_n {
                fwords[8 + k] = spos as u32 + depths[k];
                fwords[264 + k] = anc_masks[k];
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
            let par_s = [heads as u32, kv as u32, (slice_pages * 32) as u32, 0u32, 0, 0, 0, 0];
            gpu.run_items(&[Item::Dispatch2(&p3, bytemuck::cast_slice(&par_s), heads as u32, tree_n as u32, true)], 1)?;
            let mut r = vec![0f32; tree_n * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
            let g = &got_bat[si * tree_n * heads * 128..(si + 1) * tree_n * heads * 128];
            let max_err = r.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                g.iter().all(|v| v.is_finite()) && max_err < 2.5e-2,
                "ATTN_OP==3 paged INT8 batched slot={si} glob_base={base_row} pos={spos}: max_err={max_err}"
            );
        }
    }

    // 4. Extreme V-scale stress test in ATTN_OP==2 (v_scale ~ 40 and v_scale ~ 4000 -> must never overflow half!)
    {
        let (ring, n) = (512usize, 300usize);
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        for phys in 0..n {
            let v_mag = if phys % 73 == 5 { 500_000.0f32 } else if phys % 29 == 3 { 5_000.0f32 } else { 1.0f32 };
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                for d in 0..128 {
                    kv_arr[d] = ((phys * 17 + h * 31 + d * 3) as f32 * 0.13).sin() * 1.2 + if phys % 73 == 5 { 2.5 } else { 0.0 };
                    vv_arr[d] = ((phys * 23 + h * 11 + d * 5) as f32 * 0.19).cos() * v_mag;
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, phys, h, &kv_arr, &vv_arr);
            }
        }
        let q_all: Vec<f32> = (0..n * heads * 128).map(|i| ((i as f32) * 0.07).sin() + 0.5).collect();
        let gate_all: Vec<f32> = vec![0.5f32; n * heads * 128];
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, 0u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(&gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf, true, true, false)?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = 0;
        fwords[1] = n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true)];
        nax.push_items(&params, n as u32, AttnMode::Causal, false, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; n * heads * 128];
        let mut g = vec![0f32; n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
        let max_ref = r.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let max_rel = r.iter().zip(&g).map(|(a, b)| (a - b).abs() / max_ref).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_rel < 2.5e-2,
            "ATTN_OP==2 extreme v_scale: finite={} max_rel={max_rel}",
            g.iter().all(|v| v.is_finite())
        );
    }

    // 5. Extreme attention-sink p_hi FP32 overflow stress test (s_0 - s_other ~ 115 log2, vsc ~ 8e-5 -> p_hi ~ 2e-37).
    // Must never compute 127/p_hi = +Inf -> 0 * +Inf = NaN in ATTN_OP==2 or ATTN_OP==3!
    {
        let (ring, n) = (512usize, 300usize);
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        for phys in 0..n {
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                if phys == 0 {
                    // dot(Q, K_0) / sqrt(128) / ln(2) ~ 115 log2 units (Q_d = 1.0, K_0_d = 7.05 -> dot/11.3137/0.69315 = 115.0)
                    kv_arr.fill(7.05f32);
                    for d in 0..128 {
                        vv_arr[d] = if d % 2 == 0 { 1.0f32 } else { -0.5f32 };
                    }
                } else {
                    kv_arr.fill(0.0f32);
                    // Half tokens in each later page have V = 0 (wv == 0), half have quiet V = 0.01 (vsc = 7.87e-5 -> wv ~ 2e-39..3e-37)
                    if phys % 2 == 0 {
                        vv_arr.fill(0.01f32);
                    }
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, phys, h, &kv_arr, &vv_arr);
            }
        }
        let q_all = vec![1.0f32; n * heads * 128];
        let gate_all = vec![0.0f32; n * heads * 128];
        let q_buf = upload(&gpu, &q_all)?;
        let gate_buf = upload(&gpu, &gate_all)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((n * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((n * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, 0u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(&gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf, true, true, false)?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = 0;
        fwords[1] = n as u32;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, n as u32, true)];
        nax.push_items(&params, n as u32, AttnMode::Causal, false, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; n * heads * 128];
        let mut g = vec![0f32; n * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
        let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_err < 2.5e-2,
            "ATTN_OP==2 extreme sink p_hi overflow: finite={} max_err={max_err}",
            g.iter().all(|v| v.is_finite())
        );

        // Same cache on ATTN_OP==3 (Causal verify at pos=280, n=8)
        fwords[0] = 280;
        fwords[1] = 8;
        fwords[2] = 0;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items3 = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, 8, true)];
        nax.push_items(&params, 8, AttnMode::Tree, false, true, &mut items3);
        gpu.run_items(&items3, 1)?;
        let mut r3 = vec![0f32; 8 * heads * 128];
        let mut g3 = vec![0f32; 8 * heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r3))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g3))?;
        let err3 = r3.iter().zip(&g3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            g3.iter().all(|v| v.is_finite()) && err3 < 2.5e-2,
            "ATTN_OP==3 extreme sink p_hi overflow: finite={} max_err={err3}",
            g3.iter().all(|v| v.is_finite())
        );
    }

    // 6. Attention-sink + diffuse quiet-V background on ATTN_OP==0 (catches half(w * vsc) underflow).
    // Token 0 has s_0 = 13.2877 log2 (exp2 = 10000) & V_0 = 0; tokens 1..512 have s_j = 0 (w_j = 1e-4) & V_j = 0.02
    // (vsc = 0.02/127 = 1.57e-4 -> w_j * vsc = 1.57e-8 < FP16 min subnormal 5.96e-8!).
    {
        let (ring, pos) = (544usize, 512usize);
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        for phys in 0..=pos {
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                if phys == 0 {
                    // dot(Q, K_0) / sqrt(128) / ln(2) = 13.2877 -> K_0_d = 13.2877 * 0.693147 * sqrt(128) / 128 = 0.8140
                    kv_arr.fill(0.8140f32);
                } else {
                    vv_arr.fill(0.02f32);
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, phys, h, &kv_arr, &vv_arr);
            }
        }
        let q_one = vec![1.0f32; heads * 128];
        let gate_one = vec![0.0f32; heads * 128];
        let q_buf = upload(&gpu, &q_one)?;
        let gate_buf = upload(&gpu, &gate_one)?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, 0u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax = attn_nax::TargetAttnNax::new(&gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf, true, true, false)?;
        let mut fwords = vec![0u32; FRAME_WORDS as usize];
        fwords[0] = pos as u32;
        fwords[1] = 1;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
        let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, 1, true)];
        nax.push_items(&params, 1, AttnMode::Causal, true, true, &mut items);
        gpu.run_items(&items, 1)?;
        let mut r = vec![0f32; heads * 128];
        let mut g = vec![0f32; heads * 128];
        gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
        gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
        let ref_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(ref_mag > 4e-4, "expected non-trivial diffuse background output, got {ref_mag}");
        let max_rel = r.iter().zip(&g).map(|(a, b)| (a - b).abs() / ref_mag).fold(0.0f32, f32::max);
        assert!(
            g.iter().all(|v| v.is_finite()) && max_rel < 5e-2,
            "ATTN_OP==0 quiet-V diffuse background underflow: ref={ref_mag:.6} max_rel={max_rel:.5}"
        );
    }

    // 7. Coverage: ATTN_OP==0 SWA do_tree_blk (direct 32-node aligned + wrapped 16-node) & TargetAttnNaxBatch prefill/decode/SWA verify_direct.
    {
        let (window, ring) = (128usize, 160usize);
        let mut cache_raw = vec![0xFFu8; (ring / 32) * kv * page_bytes];
        for phys in 0..ring {
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                for d in 0..128 {
                    kv_arr[d] = ((phys * 17 + h * 29 + d * 3) as f32 * 0.11).sin() * 1.1;
                    vv_arr[d] = ((phys * 19 + h * 13 + d * 5) as f32 * 0.13).cos() * 0.9;
                }
                pack_paged_q8_kv_row(&mut cache_raw, kv, phys, h, &kv_arr, &vv_arr);
            }
        }
        let q_buf = upload(&gpu, &(0..32 * heads * 128).map(|i| ((i as f32) * 0.05).sin()).collect::<Vec<_>>())?;
        let gate_buf = upload(&gpu, &(0..32 * heads * 128).map(|i| ((i as f32) * 0.03).cos()).collect::<Vec<_>>())?;
        let cache_buf = upload(&gpu, &cache_raw)?;
        let out_ref = gpu.alloc((32 * heads * 128 * 4) as u64)?;
        let out_nax = gpu.alloc((32 * heads * 128 * 4) as u64)?;
        let params = [heads as u32, kv as u32, ring as u32, window as u32, 0, 0, 0, 0];
        let p3 = pipeline_with_kv_opts(&gpu, 3, 0, &[&q_buf, &cache_buf, &gate_buf, &out_ref, &frame_buf], true, false, true)?;
        let nax_swa = attn_nax::TargetAttnNax::new(&gpu, &q_buf, &cache_buf, &gate_buf, &out_nax, &p_out, &p_stats, &frame_buf, true, true, true)?;
        for &(spos, sn) in &[(32usize, 32usize), (148usize, 16usize)] {
            let mut fwords = vec![0u32; FRAME_WORDS as usize];
            fwords[0] = spos as u32;
            fwords[1] = sn as u32;
            fwords[2] = 2; // Tree
            for k in 0..sn {
                fwords[8 + k] = (spos + k) as u32;
                fwords[264 + k] = if k == 31 { u32::MAX } else { (1u32 << (k + 1)) - 1 };
            }
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fwords))?;
            let mut items = vec![Item::Dispatch2(&p3, bytemuck::cast_slice(&params), heads as u32, sn as u32, true)];
            nax_swa.push_items(&params, sn as u32, AttnMode::Tree, false, true, &mut items);
            gpu.run_items(&items, 1)?;
            let mut r = vec![0f32; sn * heads * 128];
            let mut g = vec![0f32; sn * heads * 128];
            gpu.read_buf(&out_ref, bytemuck::cast_slice_mut(&mut r))?;
            gpu.read_buf(&out_nax, bytemuck::cast_slice_mut(&mut g))?;
            let max_err = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                g.iter().all(|v| v.is_finite()) && max_err < 2.5e-2,
                "ATTN_OP==0 SWA do_tree_blk paged INT8 spos={spos} sn={sn}: max_err={max_err}"
            );
        }

        // TargetAttnNaxBatch push_prefill (Global + SWA) & push_decode (Global) for paged INT8.
        let (b_ring, b_win) = (160usize, 128usize);
        let tot_rows = 2 * b_ring;
        let mut b_cache = vec![0xFFu8; (tot_rows / 32) * kv * page_bytes];
        for r in 0..tot_rows {
            for h in 0..kv {
                let mut kv_arr = [0f32; 128];
                let mut vv_arr = [0f32; 128];
                for d in 0..128 {
                    kv_arr[d] = ((r * 23 + h * 17 + d * 3) as f32 * 0.12).sin() * 1.1;
                    vv_arr[d] = ((r * 13 + h * 29 + d * 7) as f32 * 0.15).cos() * 0.8;
                }
                pack_paged_q8_kv_row(&mut b_cache, kv, r, h, &kv_arr, &vv_arr);
            }
        }
        let s_lens = [37usize, 51usize];
        let tot_n = s_lens[0] + s_lens[1];
        let bq: Vec<f32> = (0..tot_n * heads * 128).map(|i| ((i as f32) * 0.07).sin()).collect();
        let bg: Vec<f32> = (0..tot_n * heads * 128).map(|i| ((i as f32) * 0.04).cos()).collect();
        let bq_buf = upload(&gpu, &bq)?;
        let bg_buf = upload(&gpu, &bg)?;
        let bc_buf = upload(&gpu, &b_cache)?;
        let bout_buf = gpu.alloc((tot_n * heads * 128 * 4) as u64)?;
        let mut rows = Vec::new();
        let mut tiles = Vec::new();
        let mut r0 = 0u32;
        for (si, &slen) in s_lens.iter().enumerate() {
            let base = (si * b_ring) as u32;
            for t in 0..slen {
                rows.push(batch::BatchRow { pos: t as u32, phys_rel: t as u32, swa_base: base, glob_base: base });
            }
            for local in (0..slen).step_by(2) {
                let tn = (slen - local).min(2) as u32;
                tiles.push(batch::BatchTile {
                    row0: r0 + local as u32,
                    tile_n: tn,
                    slot_pos: 0,
                    slot_row0: r0,
                    slot_n: slen as u32,
                    swa_base: base,
                    glob_base: base,
                    flags: 0,
                });
            }
            r0 += slen as u32;
        }
        let mut bmeta = vec![0u32; batch::BATCH_META_WORDS as usize];
        let r_u32: &[u32] = bytemuck::cast_slice(&rows);
        let t_u32: &[u32] = bytemuck::cast_slice(&tiles);
        bmeta[..r_u32.len()].copy_from_slice(r_u32);
        bmeta[5120..5120 + t_u32.len()].copy_from_slice(t_u32);
        gpu.write_buf(&batch_meta_buf, bytemuck::cast_slice(&bmeta))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, tot_n as u32, 0, 0]))?;
        for &is_local in &[false, true] {
            let win = if is_local { b_win as u32 } else { 0u32 };
            let nax_b = attn_nax::TargetAttnNaxBatch::new(
                &gpu, &bq_buf, &bc_buf, &bg_buf, &bout_buf, &p_out, &p_stats, &frame_buf, &batch_meta_buf,
                true, true, is_local,
            )?;
            let par = [heads as u32, kv as u32, b_ring as u32, win, 0, 0, 0, 0];
            let mut items = Vec::new();
            nax_b.push_prefill(&par, tiles.len() as u32, true, &mut items);
            gpu.run_items(&items, 1)?;
            let mut got = vec![0f32; tot_n * heads * 128];
            gpu.read_buf(&bout_buf, bytemuck::cast_slice_mut(&mut got))?;
            let mut off = 0usize;
            for (si, &slen) in s_lens.iter().enumerate() {
                let sp0 = (si * b_ring) >> 5;
                let sp_cnt = b_ring >> 5;
                let sub_c = upload(&gpu, &b_cache[sp0 * kv * page_bytes..(sp0 + sp_cnt) * kv * page_bytes])?;
                let sub_q = upload(&gpu, &bq[off * heads * 128..(off + slen) * heads * 128])?;
                let sub_g = upload(&gpu, &bg[off * heads * 128..(off + slen) * heads * 128])?;
                let sub_r = gpu.alloc((slen * heads * 128 * 4) as u64)?;
                let p3_s = pipeline_with_kv_opts(&gpu, 3, 0, &[&sub_q, &sub_c, &sub_g, &sub_r, &frame_buf], true, false, true)?;
                let mut fs = vec![0u32; FRAME_WORDS as usize];
                fs[0] = 0;
                fs[1] = slen as u32;
                gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fs))?;
                gpu.run_items(&[Item::Dispatch2(&p3_s, bytemuck::cast_slice(&par), heads as u32, slen as u32, true)], 1)?;
                let mut rv = vec![0f32; slen * heads * 128];
                gpu.read_buf(&sub_r, bytemuck::cast_slice_mut(&mut rv))?;
                let gv = &got[off * heads * 128..(off + slen) * heads * 128];
                let err = rv.iter().zip(gv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    gv.iter().all(|v| v.is_finite()) && err < 2.5e-2,
                    "TargetAttnNaxBatch push_prefill paged INT8 local={is_local} slot={si}: max_err={err}"
                );
                off += slen;
            }
        }
        // TargetAttnNaxBatch push_decode (2 slots at pos=73 and pos=140, Global)
        let d_poss = [73usize, 140usize];
        let mut drows = Vec::new();
        let mut dtiles = Vec::new();
        for (si, &dp) in d_poss.iter().enumerate() {
            let base = (si * b_ring) as u32;
            drows.push(batch::BatchRow { pos: dp as u32, phys_rel: dp as u32, swa_base: base, glob_base: base });
            dtiles.push(batch::BatchTile {
                row0: si as u32,
                tile_n: 1,
                slot_pos: dp as u32,
                slot_row0: si as u32,
                slot_n: 1,
                swa_base: base,
                glob_base: base,
                flags: 0,
            });
        }
        let mut dbmeta = vec![0u32; batch::BATCH_META_WORDS as usize];
        let dr_u32: &[u32] = bytemuck::cast_slice(&drows);
        let dt_u32: &[u32] = bytemuck::cast_slice(&dtiles);
        dbmeta[..dr_u32.len()].copy_from_slice(dr_u32);
        dbmeta[5120..5120 + dt_u32.len()].copy_from_slice(dt_u32);
        gpu.write_buf(&batch_meta_buf, bytemuck::cast_slice(&dbmeta))?;
        gpu.write_buf(&frame_buf, bytemuck::cast_slice(&[0u32, 2, 0, 0]))?;
        let nax_bd = attn_nax::TargetAttnNaxBatch::new(
            &gpu, &bq_buf, &bc_buf, &bg_buf, &bout_buf, &p_out, &p_stats, &frame_buf, &batch_meta_buf,
            true, true, false,
        )?;
        let dpar = [heads as u32, kv as u32, b_ring as u32, 0, 0, 0, 0, 0];
        let mut ditems = Vec::new();
        nax_bd.push_decode(&dpar, 2, 2, true, &mut ditems);
        gpu.run_items(&ditems, 1)?;
        let mut dgot = vec![0f32; 2 * heads * 128];
        gpu.read_buf(&bout_buf, bytemuck::cast_slice_mut(&mut dgot))?;
        for (si, &dp) in d_poss.iter().enumerate() {
            let sp0 = (si * b_ring) >> 5;
            let sp_cnt = b_ring >> 5;
            let sub_c = upload(&gpu, &b_cache[sp0 * kv * page_bytes..(sp0 + sp_cnt) * kv * page_bytes])?;
            let sub_q = upload(&gpu, &bq[si * heads * 128..(si + 1) * heads * 128])?;
            let sub_g = upload(&gpu, &bg[si * heads * 128..(si + 1) * heads * 128])?;
            let sub_r = gpu.alloc((heads * 128 * 4) as u64)?;
            let p3_s = pipeline_with_kv_opts(&gpu, 3, 0, &[&sub_q, &sub_c, &sub_g, &sub_r, &frame_buf], true, false, true)?;
            let mut fs = vec![0u32; FRAME_WORDS as usize];
            fs[0] = dp as u32;
            fs[1] = 1;
            gpu.write_buf(&frame_buf, bytemuck::cast_slice(&fs))?;
            gpu.run_items(&[Item::Dispatch2(&p3_s, bytemuck::cast_slice(&dpar), heads as u32, 1, true)], 1)?;
            let mut rv = vec![0f32; heads * 128];
            gpu.read_buf(&sub_r, bytemuck::cast_slice_mut(&mut rv))?;
            let gv = &dgot[si * heads * 128..(si + 1) * heads * 128];
            let err = rv.iter().zip(gv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                gv.iter().all(|v| v.is_finite()) && err < 2.5e-2,
                "TargetAttnNaxBatch push_decode paged INT8 slot={si}: max_err={err}"
            );
        }
    }
    Ok(())
}

#[test]
fn glimmer_metal_kv_snapshot_round_trip() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("lunatic-glimmer-kvsnap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy-glimmer.gguf");
    let snap_path = tmp.join("glimmer.kv");
    toy_glimmer(&gguf_path)?;

    let g = gguf::Gguf::open(&gguf_path)?;
    let Ok(gpu) = device(&g, 128) else {
        let _ = std::fs::remove_dir_all(&tmp);
        return Ok(());
    };
    let prefix: Vec<u32> = (1..=24).collect();
    let full: Vec<u32> = prefix.iter().copied().chain([25, 26, 27, 28]).collect();

    // 1. Prefill prefix, save snapshot, then continue in-memory for the reference logits.
    let mut m1 = Glimmer::new(&g, &gpu, 128)?;
    m1.enable_auto_history_banks(&gpu);
    m1.set_kv_snapshot(Some(snap_path.clone()), &gguf_path);
    let _ = m1.eval_logits(&gpu, &prefix)?;
    assert!(m1.save_kv_snapshot(&gpu)?, "expected glimmer save_kv_snapshot to write");
    let (ref_logits, _) = m1.eval_logits(&gpu, &full)?;
    drop(m1);

    // 2. Open fresh Glimmer, restore snapshot, and extend with the 4-token suffix.
    let mut m2 = Glimmer::new(&g, &gpu, 128)?;
    m2.enable_auto_history_banks(&gpu);
    m2.set_kv_snapshot(Some(snap_path.clone()), &gguf_path);
    assert!(m2.restore_kv_snapshot(&gpu)?, "expected glimmer restore_kv_snapshot to succeed");
    assert_eq!(m2.reusable_prefix_len(&full), prefix.len());
    let (got_logits, _) = m2.eval_logits(&gpu, &full)?;
    let max_diff = ref_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "glimmer kv_snapshot max_diff={max_diff}");
    let ref_top = ref_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let got_top = got_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(got_top, ref_top, "glimmer kv_snapshot argmax mismatch");
    drop(m2);

    // 3. Mismatched ctx header rejected cleanly.
    let mut m_ctx = Glimmer::new(&g, &gpu, 256)?;
    m_ctx.set_kv_snapshot(Some(snap_path.clone()), &gguf_path);
    assert!(!m_ctx.restore_kv_snapshot(&gpu)?, "mismatched ctx must be rejected");
    drop(m_ctx);

    // 4. Out-of-range `oldest` rejected cleanly.
    {
        let mut bad_old = std::fs::read(&snap_path)?;
        // Header is 11 * 8 = 88 bytes, followed by len (8 B) then oldest (8 B).
        bad_old[96..104].copy_from_slice(&(prefix.len() as u64 + 1).to_le_bytes());
        let old_path = tmp.join("glimmer-bad-oldest.kv");
        std::fs::write(&old_path, &bad_old)?;
        let mut m_old = Glimmer::new(&g, &gpu, 128)?;
        m_old.set_kv_snapshot(Some(old_path), &gguf_path);
        assert!(!m_old.restore_kv_snapshot(&gpu)?, "invalid oldest must be rejected");
    }

    // 5. Corrupt file rejected cleanly.
    let mut bad = std::fs::read(&snap_path)?;
    bad[0] ^= 0xff;
    std::fs::write(&snap_path, &bad)?;
    let mut m_bad = Glimmer::new(&g, &gpu, 128)?;
    m_bad.set_kv_snapshot(Some(snap_path), &gguf_path);
    assert!(!m_bad.restore_kv_snapshot(&gpu)?, "corrupt snapshot must be rejected");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

// ── Multi-slot full-context bank_cache, incremental ragged prefill & 128K batch_ctx (EGoHkn) ──

/// 52-layer, `h = ff = 256`, `heads = 32, kv = 2` (GQA=16 for Apple10 NAX multi-slot), `vocab = 64`.
fn toy_glimmer_multislot(path: &std::path::Path) -> Result<()> {
    const L: usize = 52;
    const H: usize = 256;
    const FF: usize = 256;
    const HEADS: usize = 32;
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
    b.add_u32("muse-glimmer.context_length", 8192);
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
    let mut seed = 101u64;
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

#[test]
fn choose_batch_ctx_reserves_bank_headroom_and_scales_uncapped() -> Result<()> {
    let model_bytes = 15_500u64 << 20;
    let draft_bytes = 1_000u64 << 20;
    let ctx = 262_144u32;
    let chunk = 1024u32;

    // 48 GiB M5 Pro (~36 GiB Metal working set) with --kv-q8 --slots 4 scales past 128K
    // (~250K) without an arbitrary 128K ceiling while still reserving 6-bank headroom.
    let ctx_48g_q8 = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        None,
    )?;
    assert!(
        ctx_48g_q8 > 131_072 && ctx_48g_q8 <= ctx,
        "48 GiB --kv-q8 --slots 4 should scale above 128K up to ctx, got {ctx_48g_q8}"
    );
    assert!(ctx_48g_q8.is_multiple_of(256));

    // 48 GiB M5 Pro with --kv-q8 --slots 2 reaches full ctx (262,144).
    let ctx_48g_q8_s2 = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        2,
        None,
    )?;
    assert_eq!(ctx_48g_q8_s2, ctx, "48 GiB --kv-q8 --slots 2 should reach full ctx");

    // Tighter budget (32 GiB Mac, ~24 GiB working set) with --kv-q8 --slots 4 must reserve
    // bank_cache headroom and stay well below 64K (without bank reservation it would hit 64K+).
    let ctx_32g_q8 = batch::choose_batch_ctx_for_budget(
        24u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        None,
    )?;
    assert!(
        ctx_32g_q8 < 65_536,
        "tighter 24 GiB working set must reserve bank_cache headroom and stay < 64K, got {ctx_32g_q8}"
    );
    assert!(ctx_32g_q8.is_multiple_of(256));

    // FP16 KV also scales naturally past 64K (~104K) on 48 GiB --slots 4 instead of an
    // arbitrary 64K cap, while still staying strictly below Q8 KV for the same budget.
    let ctx_48g_f16 = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        false,
        true,
        true,
        4,
        None,
    )?;
    assert!(
        ctx_48g_f16 > 65_536 && ctx_48g_f16 < ctx_48g_q8,
        "48 GiB FP16 KV --slots 4 should scale above 64K while remaining below Q8 KV, got {ctx_48g_f16}"
    );
    assert!(ctx_48g_f16.is_multiple_of(256));

    // Large working set (128 GiB Mac, ~96 GiB Metal working set) scales all the way to 1M ctx.
    let ctx_128g_1m = batch::choose_batch_ctx_for_budget(
        96u64 << 30,
        model_bytes,
        1_048_576,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        None,
    )?;
    assert_eq!(ctx_128g_1m, 1_048_576, "96 GiB working set --kv-q8 --slots 4 should reach 1M ctx");

    // Single slot always keeps full ctx.
    let ctx_c1 = batch::choose_batch_ctx_for_budget(
        24u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        1,
        None,
    )?;
    assert_eq!(ctx_c1, ctx);

    // Unusable working set returns Err.
    assert!(
        batch::choose_batch_ctx_for_budget(
            8u64 << 30,
            model_bytes,
            ctx,
            chunk,
            draft_bytes,
            true,
            true,
            true,
            4,
            None,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn choose_batch_ctx_slot_ctx_override_and_validation() -> Result<()> {
    // Parser validation.
    assert_eq!(batch::parse_slot_ctx_override(None)?, None);
    assert_eq!(batch::parse_slot_ctx_override(Some(""))?, None);
    assert_eq!(batch::parse_slot_ctx_override(Some("   "))?, None);
    assert_eq!(batch::parse_slot_ctx_override(Some("262144"))?, Some(262_144));
    for bad in ["0", "-1", "abc", "128k"] {
        let err = batch::parse_slot_ctx_override(Some(bad)).unwrap_err().to_string();
        assert!(
            err.contains("--slot-ctx") && err.contains("LUNATIC_GLIMMER_SLOT_CTX"),
            "bad value {bad:?} should mention flag and env var, got: {err}"
        );
    }

    let model_bytes = 15_500u64 << 20;
    let draft_bytes = 1_000u64 << 20;
    let ctx = 262_144u32;
    let chunk = 1024u32;

    // Explicit --slot-ctx 262144 on 48 GiB M5 Pro --kv-q8 --slots 4 succeeds (trades 6-full-bank
    // reserve for full 256K across all 4 slots while leaving >10 GiB inside working set).
    let full = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        Some(262_144),
    )?;
    assert_eq!(full, 262_144);

    // Explicit smaller override lowers batch_ctx cleanly.
    let small = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        Some(65_536),
    )?;
    assert_eq!(small, 65_536);

    // Override larger than ctx clamps to ctx.
    let clamped = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        Some(524_288),
    )?;
    assert_eq!(clamped, ctx);

    // Non-multiple-of-32 override aligns down to 32 to preserve paged NAX KV.
    let aligned32 = batch::choose_batch_ctx_for_budget(
        36u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        Some(100_001),
    )?;
    assert_eq!(aligned32, 100_000);
    assert!(aligned32.is_multiple_of(32));

    // Explicit override exceeding Metal working set fails fast with multi-slot + --slot-ctx context.
    let over = batch::choose_batch_ctx_for_budget(
        22u64 << 30,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        Some(262_144),
    )
    .unwrap_err()
    .to_string();
    assert!(
        over.contains("multi-slot") && over.contains("--slot-ctx"),
        "over-budget error should identify multi-slot and --slot-ctx, got: {over}"
    );

    // Zero override always errors, even with slots == 1.
    assert!(
        batch::choose_batch_ctx_for_budget(
            36u64 << 30,
            model_bytes,
            ctx,
            chunk,
            draft_bytes,
            true,
            true,
            true,
            1,
            Some(0),
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn should_skip_draft_for_wave_predicate() {
    let swa_ring = 3072usize;
    assert!(!batch::should_skip_draft_for_wave(&[], swa_ring));
    assert!(batch::should_skip_draft_for_wave(&[3072], swa_ring));
    assert!(batch::should_skip_draft_for_wave(&[4096, 3072], swa_ring));
    assert!(!batch::should_skip_draft_for_wave(&[4096, 3071], swa_ring));
    assert!(!batch::should_skip_draft_for_wave(&[0], swa_ring));
}

#[test]
fn multislot_full_context_bank_and_prompt_anchor_gpu_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        eprintln!("Skipping Glimmer multi-slot bank parity test: requires Apple10+ NAX");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-ms.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;

    // Verify BOTH paged FP16 KV (`kv_q8 = false`) and paged INT8 KV (`kv_q8 = true`) with
    // non-32-aligned prefix hits (`h % 32 != 0`).
    for kv_q8 in [false, true] {
        let mut model = Glimmer::build_with_slots_kv(&g, &gpu, 4608, None, 3, Some(256), kv_q8)?;
        assert!(model.kv_paged, "expected paged KV for kv_q8={kv_q8}");
        model.bank_cache.max_banks = 4;
        let swa_ring = model.swa_ring_len();
        assert_eq!(swa_ring, (WINDOW + 256) as usize);

        // Non-32-aligned prompt strictly > swa_ring (2304 + 137 = 2441, 2441 % 32 == 9).
        let prompt_len = swa_ring + 137;
        assert_ne!(prompt_len % 32, 0);
        let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 17 + 5) % 60) as u32).collect();

        // 1. Prefill on slot 1 -> automatically saves bank + prompt_anchor at prompt_len.
        let mut reqs = [(1usize, prompt.as_slice(), None)];
        let (first, hits) = model.prefill_ragged_slots(&gpu, &mut reqs)?;
        assert_eq!(hits, vec![0]);
        assert_eq!(model.bank_cache.banks.len(), 1);
        assert!(
            model.bank_cache.banks[0].prompt_anchor.is_some(),
            "prefill > swa_ring must capture prompt_anchor (kv_q8={kv_q8})"
        );

        // 2. Extend slot 1 by 400 tokens so tip oldest > prompt_len - (WINDOW - 1), evicting prompt_len from tip SWA!
        let mut cur = first[0];
        let mut pos = prompt_len;
        let mut slot1_toks = prompt.clone();
        for _ in 0..400 {
            let mut samp = [None];
            let next = model.step_batched_slots(&gpu, &[1], &[cur], &[pos], &mut samp)?;
            slot1_toks.push(cur);
            pos += 1;
            cur = next[0];
        }
        let slot1_oldest = slot1_toks.len().saturating_sub(swa_ring);
        assert!(
            slot1_oldest > prompt_len - (WINDOW as usize - 1),
            "tip oldest {slot1_oldest} must evict prompt_len {prompt_len} window"
        );
        model.sync_slot_to_bank(&gpu, 1, &slot1_toks, slot1_oldest, false)?;
        assert_eq!(model.bank_cache.banks.len(), 1, "slot 1 completion sync must update bank 0 in place");
        assert!(
            model.bank_cache.banks[0].prompt_anchor.as_ref().is_some_and(|a| a.pos == prompt_len),
            "completion sync must preserve prompt_anchor at prompt_len"
        );

        // Helper: decode 4 greedy tokens from a slot after prefill.
        let decode4 = |m: &mut Glimmer, slot: usize, start_pos: usize, first_tok: u32| -> Result<Vec<u32>> {
            let mut out = vec![first_tok];
            let mut p = start_pos;
            let mut c = first_tok;
            for _ in 1..4 {
                let mut samp = [None];
                let next = m.step_batched_slots(&gpu, &[slot], &[c], &[p], &mut samp)?;
                p += 1;
                c = next[0];
                out.push(c);
            }
            Ok(out)
        };

        // 3a. Tip restore into a DIFFERENT slot (slot 2): slot1_toks + 3 new tokens!
        let mut tip_followup = slot1_toks.clone();
        tip_followup.extend_from_slice(&[51, 52, 53]);
        let mut tip_req = [(2usize, tip_followup.as_slice(), None)];
        let (tip_first, tip_hits) = model.prefill_ragged_slots(&gpu, &mut tip_req)?;
        assert_eq!(tip_hits, vec![slot1_toks.len()], "tip restore must hit full slot1_toks len");
        let tip_warm = decode4(&mut model, 2, tip_followup.len(), tip_first[0])?;

        // 3b. prompt_anchor restore into a DIFFERENT slot (slot 2) after tip SWA drifted past prompt_len!
        let mut anc_followup = prompt.clone();
        anc_followup.extend_from_slice(&[54, 55, 56]);
        let mut anc_req = [(2usize, anc_followup.as_slice(), None)];
        let (anc_first, anc_hits) = model.prefill_ragged_slots(&gpu, &mut anc_req)?;
        assert_eq!(anc_hits, vec![prompt_len], "followup after SWA drift must hit prompt_anchor");
        let anc_warm = decode4(&mut model, 2, anc_followup.len(), anc_first[0])?;

        // 3c. Branching non-32-aligned hit 19 tokens before prompt_anchor on slot 0!
        let branch_len = prompt_len - 19;
        assert_ne!(branch_len % 32, 0);
        let mut br_followup = prompt[..branch_len].to_vec();
        br_followup.extend_from_slice(&[57, 58, 59]);
        let mut br_req = [(0usize, br_followup.as_slice(), None)];
        let (br_first, br_hits) = model.prefill_ragged_slots(&gpu, &mut br_req)?;
        assert_eq!(br_hits, vec![branch_len], "branching prompt must hit prompt_anchor at non-32-aligned len");
        let br_warm = decode4(&mut model, 0, br_followup.len(), br_first[0])?;

        // 4. Cold references (after reset() clears all banks).
        let cold_decode4 = |m: &mut Glimmer, ids: &[u32]| -> Result<Vec<u32>> {
            m.reset();
            let mut r = [(0usize, ids, None)];
            let (f, h) = m.prefill_ragged_slots(&gpu, &mut r)?;
            assert_eq!(h, vec![0]);
            decode4(m, 0, ids.len(), f[0])
        };
        let tip_cold = cold_decode4(&mut model, &tip_followup)?;
        let anc_cold = cold_decode4(&mut model, &anc_followup)?;
        let br_cold = cold_decode4(&mut model, &br_followup)?;

        assert_eq!(tip_warm, tip_cold, "batched tip restore diverged from cold (kv_q8={kv_q8})");
        assert_eq!(anc_warm, anc_cold, "batched prompt_anchor restore diverged from cold (kv_q8={kv_q8})");
        assert_eq!(br_warm, br_cold, "batched branching prompt_anchor restore diverged from cold (kv_q8={kv_q8})");
    }
    Ok(())
}

#[test]
fn c1_slot0_and_multislot_share_bank_cache_both_directions_gpu_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        eprintln!("Skipping Glimmer c=1 <-> multi-slot bank sharing test: requires Apple10+ NAX");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-share.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::build_with_slots(&g, &gpu, 4608, None, 3, Some(256))?;
    model.bank_cache.max_banks = 4;
    let swa_ring = model.swa_ring_len();
    let prompt_len = swa_ring + 99; // non-32-aligned > swa_ring

    // Direction 1: c=1 slot 0 generates -> multi-slot slot 2 restores tip & slot 1 restores prompt_anchor.
    let prompt_a: Vec<u32> = (0..prompt_len).map(|i| ((i * 7 + 1) % 60) as u32).collect();
    let mut c1_gen = Vec::new();
    model.generate(&gpu, &prompt_a, 8, None, &mut |t| {
        c1_gen.push(t);
        true
    })?;
    assert_eq!(c1_gen.len(), 8);

    // c=1 synced prompt_a + c1_gen[..7] into bank[0] (and prompt_anchor at prompt_len).
    let mut ms_tip = prompt_a.clone();
    ms_tip.extend_from_slice(&c1_gen[..7]);
    ms_tip.extend_from_slice(&[41, 42]);
    let mut req_tip = [(2usize, ms_tip.as_slice(), None)];
    let (tok_tip, hit_tip) = model.prefill_ragged_slots(&gpu, &mut req_tip)?;
    assert_eq!(hit_tip, vec![prompt_len + 7], "multi-slot slot 2 must hit c=1 bank tip");

    let mut ms_anc = prompt_a.clone();
    ms_anc.extend_from_slice(&[43, 44]);
    let mut req_anc = [(1usize, ms_anc.as_slice(), None)];
    let (tok_anc, hit_anc) = model.prefill_ragged_slots(&gpu, &mut req_anc)?;
    assert_eq!(hit_anc, vec![prompt_len], "multi-slot slot 1 must hit c=1 prompt_anchor");

    // Cold c=1 logits parity check for Direction 1.
    model.reset();
    let (cold_tip_logits, _) = model.eval_logits(&gpu, &ms_tip)?;
    model.reset();
    let (cold_anc_logits, _) = model.eval_logits(&gpu, &ms_anc)?;
    assert_eq!(tok_tip[0], sample::argmax(&cold_tip_logits), "c=1 -> multi-slot tip parity mismatch");
    assert_eq!(tok_anc[0], sample::argmax(&cold_anc_logits), "c=1 -> multi-slot anchor parity mismatch");

    // Direction 2: multi-slot slot 1 prefills & decodes -> c=1 slot 0 restores both tip and prompt_anchor.
    model.reset();
    let prompt_b: Vec<u32> = (0..prompt_len).map(|i| ((i * 11 + 2) % 60) as u32).collect();
    let mut req_b = [(1usize, prompt_b.as_slice(), None)];
    let (fb, hb) = model.prefill_ragged_slots(&gpu, &mut req_b)?;
    assert_eq!(hb, vec![0]);
    let mut s1_toks = prompt_b.clone();
    let mut cur = fb[0];
    let mut pos = prompt_len;
    for _ in 0..6 {
        let mut samp = [None];
        let next = model.step_batched_slots(&gpu, &[1], &[cur], &[pos], &mut samp)?;
        s1_toks.push(cur);
        pos += 1;
        cur = next[0];
    }
    let s1_oldest = s1_toks.len().saturating_sub(swa_ring);
    model.sync_slot_to_bank(&gpu, 1, &s1_toks, s1_oldest, false)?;

    let mut c1_tip = s1_toks.clone();
    c1_tip.extend_from_slice(&[45, 46]);
    let (warm_c1_tip, c1_tip_hit) = model.eval_logits(&gpu, &c1_tip)?;
    assert_eq!(c1_tip_hit, s1_toks.len(), "c=1 slot 0 must hit multi-slot bank tip");

    let mut c1_anc = prompt_b.clone();
    c1_anc.extend_from_slice(&[47, 48]);
    let (warm_c1_anc, c1_anc_hit) = model.eval_logits(&gpu, &c1_anc)?;
    assert_eq!(c1_anc_hit, prompt_len, "c=1 slot 0 must hit multi-slot prompt_anchor");

    model.reset();
    let (cold_c1_tip, _) = model.eval_logits(&gpu, &c1_tip)?;
    model.reset();
    let (cold_c1_anc, _) = model.eval_logits(&gpu, &c1_anc)?;
    let tip_diff = warm_c1_tip.iter().zip(&cold_c1_tip).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let anc_diff = warm_c1_anc.iter().zip(&cold_c1_anc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(tip_diff < 1e-3, "multi-slot -> c=1 tip logits diverged: {tip_diff}");
    assert!(anc_diff < 1e-3, "multi-slot -> c=1 anchor logits diverged: {anc_diff}");
    Ok(())
}

#[test]
fn multislot_bank_affinity_updates_in_place_without_sibling_eviction() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        eprintln!("Skipping Glimmer bank affinity test: requires Apple10+ NAX");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-aff.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::build_with_slots(&g, &gpu, 4608, None, 3, Some(256))?;
    // Exact boundary: slots == max_banks == 3!
    model.bank_cache.max_banks = 3;
    let swa_ring = model.swa_ring_len();
    let base_len = swa_ring + 64;

    let conv_a1: Vec<u32> = (0..base_len).map(|i| (1 + (i % 19)) as u32).collect();
    let conv_b1: Vec<u32> = (0..base_len).map(|i| (20 + (i % 19)) as u32).collect();
    let conv_c1: Vec<u32> = (0..base_len).map(|i| (40 + (i % 19)) as u32).collect();

    // Turn 1: A->slot 0, B->slot 1, C->slot 2.
    let mut r1 = [
        (0usize, conv_a1.as_slice(), None),
        (1, conv_b1.as_slice(), None),
        (2, conv_c1.as_slice(), None),
    ];
    let (f1, h1) = model.prefill_ragged_slots(&gpu, &mut r1)?;
    assert_eq!(h1, vec![0, 0, 0]);
    assert_eq!(model.bank_cache.banks.len(), 3);

    // Decode 2 tokens on each and sync completion (so banks have tip > prompt_anchor).
    let mut pos = [base_len; 3];
    let mut cur = f1;
    let mut toks = [conv_a1.clone(), conv_b1.clone(), conv_c1.clone()];
    for _ in 0..2 {
        let mut s = [None, None, None];
        let next = model.step_batched_slots(&gpu, &[0, 1, 2], &cur, &pos, &mut s)?;
        for i in 0..3 {
            toks[i].push(cur[i]);
            pos[i] += 1;
            cur[i] = next[i];
        }
    }
    for i in 0..3 {
        let oldest = toks[i].len().saturating_sub(swa_ring);
        model.sync_slot_to_bank(&gpu, i, &toks[i], oldest, false)?;
        model.reset_seq_slot(i)?;
    }
    assert_eq!(model.bank_cache.banks.len(), 3);

    // Turn 2 (shuffled slots!):
    // - A (append-only) -> slot 2
    // - B (thinking-stripped at prompt_anchor!) -> slot 0
    // - C (append-only) -> slot 1
    let mut conv_a2 = toks[0].clone();
    conv_a2.extend_from_slice(&[5, 6, 7]);
    let mut conv_b2 = conv_b1.clone();
    conv_b2.extend_from_slice(&[25, 26, 27]);
    let mut conv_c2 = toks[2].clone();
    conv_c2.extend_from_slice(&[45, 46, 47]);

    let mut r2 = [
        (2usize, conv_a2.as_slice(), None),
        (0, conv_b2.as_slice(), None),
        (1, conv_c2.as_slice(), None),
    ];
    let (_, h2) = model.prefill_ragged_slots(&gpu, &mut r2)?;
    assert_eq!(h2[0], toks[0].len(), "A Turn 2 should hit A tip");
    assert_eq!(h2[1], conv_b1.len(), "B Turn 2 (thinking-stripped) should hit B prompt_anchor");
    assert_eq!(h2[2], toks[2].len(), "C Turn 2 should hit C tip");
    assert_eq!(model.bank_cache.banks.len(), 3, "in-place affinity updates must not allocate extra banks");
    for i in 0..3 {
        model.reset_seq_slot(i)?;
    }

    // Turn 3: verify ALL 3 sibling conversations are STILL cached (none evicted!).
    let mut conv_a3 = conv_a2.clone();
    conv_a3.push(8);
    let mut conv_b3 = conv_b2.clone();
    conv_b3.push(28);
    let mut conv_c3 = conv_c2.clone();
    conv_c3.push(48);
    let mut r3 = [
        (1usize, conv_a3.as_slice(), None),
        (2, conv_b3.as_slice(), None),
        (0, conv_c3.as_slice(), None),
    ];
    let (_, h3) = model.prefill_ragged_slots(&gpu, &mut r3)?;
    assert_eq!(h3, vec![conv_a2.len(), conv_b2.len(), conv_c2.len()], "no sibling bank may be evicted");
    Ok(())
}

#[test]
fn incremental_ragged_prefill_interleaved_with_decode_gpu_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        eprintln!("Skipping Glimmer incremental prefill test: requires Apple10+ NAX");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-inc.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::build_with_slots(&g, &gpu, 4608, None, 3, Some(256))?;
    let swa_ring = model.swa_ring_len();

    let short_p: Vec<u32> = (0..48).map(|i| ((i * 5 + 3) % 60) as u32).collect();
    // Long prompt > swa_ring + 300 so early waves have remaining_after >= swa_ring (draft skip!).
    let long_p: Vec<u32> = (0..(swa_ring + 320)).map(|i| ((i * 9 + 7) % 60) as u32).collect();

    // 1. Uninterrupted reference: prefill both cold, then decode 8 tokens on short_p and 4 on long_p.
    let mut ref_reqs = [(0usize, short_p.as_slice(), None), (1, long_p.as_slice(), None)];
    let (ref_first, _) = model.prefill_ragged_slots(&gpu, &mut ref_reqs)?;
    let mut ref_short = vec![ref_first[0]];
    let mut ref_long = vec![ref_first[1]];
    let mut rpos = [short_p.len(), long_p.len()];
    let mut rcur = ref_first;
    for step in 0..8 {
        if step < 4 {
            let mut s = [None, None];
            let next = model.step_batched_slots(&gpu, &[0, 1], &rcur, &rpos, &mut s)?;
            for i in 0..2 {
                rpos[i] += 1;
                rcur[i] = next[i];
            }
            ref_short.push(next[0]);
            ref_long.push(next[1]);
        } else {
            let mut s = [None];
            let next = model.step_batched_slots(&gpu, &[0], &[rcur[0]], &[rpos[0]], &mut s)?;
            rpos[0] += 1;
            rcur[0] = next[0];
            ref_short.push(next[0]);
        }
    }

    // 2. Interleaved run: slot 0 decodes while slot 1 incrementally prefills long_p in 128-row waves!
    model.reset();
    let mut s0_pf = model.begin_prefill_slot(&gpu, 0, &short_p)?;
    let w0 = {
        let mut pend = [(&mut s0_pf, short_p.as_slice(), None)];
        model.advance_prefill_wave(&gpu, &mut pend, 256)?
    };
    assert_eq!(w0.finished.len(), 1);
    assert!(!w0.draft_skipped, "finishing wave must not skip draft");
    let mut got_short = vec![w0.finished[0].1];
    let mut s0_pos = short_p.len();
    let mut s0_cur = got_short[0];

    let mut s1_pf = model.begin_prefill_slot(&gpu, 1, &long_p)?;
    let mut saw_skip = false;
    let mut saw_noskip = false;
    let mut s1_first: Option<u32> = None;
    while s1_first.is_none() {
        let w = {
            let mut pend = [(&mut s1_pf, long_p.as_slice(), None)];
            model.advance_prefill_wave(&gpu, &mut pend, 128)?
        };
        if w.draft_skipped {
            saw_skip = true;
        } else {
            saw_noskip = true;
        }
        if let Some(&(_, tok)) = w.finished.first() {
            s1_first = Some(tok);
        }
        // Interleave a decode step on slot 0 between prefill waves!
        if got_short.len() < ref_short.len() {
            let mut s = [None];
            let next = model.step_batched_slots(&gpu, &[0], &[s0_cur], &[s0_pos], &mut s)?;
            s0_pos += 1;
            s0_cur = next[0];
            got_short.push(s0_cur);
        }
    }
    assert!(saw_skip, "expected early waves with remaining_after >= swa_ring to skip draft");
    assert!(saw_noskip, "expected tail waves with remaining_after < swa_ring to enable draft");
    // Finish remaining decode tokens for both slots.
    while got_short.len() < ref_short.len() {
        let mut s = [None];
        let next = model.step_batched_slots(&gpu, &[0], &[s0_cur], &[s0_pos], &mut s)?;
        s0_pos += 1;
        s0_cur = next[0];
        got_short.push(s0_cur);
    }
    let mut got_long = vec![s1_first.unwrap()];
    let mut s1_pos = long_p.len();
    let mut s1_cur = got_long[0];
    while got_long.len() < ref_long.len() {
        let mut s = [None];
        let next = model.step_batched_slots(&gpu, &[1], &[s1_cur], &[s1_pos], &mut s)?;
        s1_pos += 1;
        s1_cur = next[0];
        got_long.push(s1_cur);
    }

    assert_eq!(got_short, ref_short, "interleaved slot 0 decode diverged from uninterrupted ref");
    assert_eq!(got_long, ref_long, "interleaved slot 1 prefill+decode diverged from uninterrupted ref");
    Ok(())
}

#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_DRAFT to verify 30B incremental prefill interleaved with batched DFlash-2"]
fn glimmer_multislot_30b_incremental_prefill_interleaved_with_dflash_parity() -> Result<()> {
    let model_path = std::env::var("GLIMMER_GGUF")?;
    let draft_path = std::env::var("GLIMMER_DRAFT")?;
    let g = Gguf::open(std::path::Path::new(&model_path))?;
    let (gpu, mut model) = Glimmer::open_opts_slots(
        &g,
        8192,
        Some(std::path::Path::new(&draft_path)),
        usize::MAX,
        false,
        3,
        None,
    )?;
    model.enable_auto_history_banks(&gpu);
    let swa_ring = model.swa_ring_len();
    let short_p: Vec<u32> = (0..64).map(|i| (10 + (i % 400)) as u32).collect();
    let long_p: Vec<u32> = (0..(swa_ring + 600)).map(|i| (20 + (i % 500)) as u32).collect();

    // Uninterrupted reference on slot 0 and slot 1.
    let mut ref_reqs = [(0usize, short_p.as_slice(), None), (1, long_p.as_slice(), None)];
    let (rf, _) = model.prefill_ragged_slots(&gpu, &mut ref_reqs)?;
    let mut ref_s0 = vec![rf[0]];
    let mut p0 = short_p.len();
    let mut c0 = rf[0];
    while ref_s0.len() < 12 {
        let mut s = [None];
        let prod = model.step_batched_spec_slots_with_samples(&gpu, &[0], &[c0], &[p0], &mut s)?;
        for &t in &prod[0] {
            p0 += 1;
            ref_s0.push(t);
        }
        c0 = *prod[0].last().unwrap();
    }
    let mut ref_s1 = vec![rf[1]];
    let mut p1 = long_p.len();
    let mut c1 = rf[1];
    while ref_s1.len() < 8 {
        let mut s = [None];
        let prod = model.step_batched_spec_slots_with_samples(&gpu, &[1], &[c1], &[p1], &mut s)?;
        for &t in &prod[0] {
            p1 += 1;
            ref_s1.push(t);
        }
        c1 = *prod[0].last().unwrap();
    }

    // Interleaved run: slot 0 decodes with step_batched_spec_slots_with_samples between slot 1 prefill waves.
    model.reset();
    let mut pf0 = model.begin_prefill_slot(&gpu, 0, &short_p)?;
    let w0 = {
        let mut pend = [(&mut pf0, short_p.as_slice(), None)];
        model.advance_prefill_wave(&gpu, &mut pend, 512)?
    };
    let mut got_s0 = vec![w0.finished[0].1];
    let mut pos0 = short_p.len();
    let mut cur0 = got_s0[0];

    let mut pf1 = model.begin_prefill_slot(&gpu, 1, &long_p)?;
    let mut skipped_waves = 0usize;
    let mut encoded_waves = 0usize;
    let mut first1: Option<u32> = None;
    while first1.is_none() {
        let w = {
            let mut pend = [(&mut pf1, long_p.as_slice(), None)];
            model.advance_prefill_wave(&gpu, &mut pend, 512)?
        };
        if !w.draft_encoded {
            assert!(w.draft_skipped);
            skipped_waves += 1;
        } else {
            assert!(!w.draft_skipped);
            encoded_waves += 1;
        }
        if let Some(&(_, tok)) = w.finished.first() {
            first1 = Some(tok);
        }
        if got_s0.len() < 12 {
            let mut s = [None];
            let prod = model.step_batched_spec_slots_with_samples(&gpu, &[0], &[cur0], &[pos0], &mut s)?;
            for &t in &prod[0] {
                pos0 += 1;
                got_s0.push(t);
            }
            cur0 = *prod[0].last().unwrap();
        }
    }
    assert!(skipped_waves >= 1, "expected at least one draft-skipped wave before tail");
    assert!(encoded_waves >= 1, "expected tail waves to run draft encode");
    let mut got_s1 = vec![first1.unwrap()];
    let mut pos1 = long_p.len();
    let mut cur1 = got_s1[0];
    while got_s1.len() < 8 {
        let mut s = [None];
        let prod = model.step_batched_spec_slots_with_samples(&gpu, &[1], &[cur1], &[pos1], &mut s)?;
        for &t in &prod[0] {
            pos1 += 1;
            got_s1.push(t);
        }
        cur1 = *prod[0].last().unwrap();
    }
    assert_eq!(&got_s0[..12], &ref_s0[..12]);
    assert_eq!(&got_s1[..8], &ref_s1[..8]);
    Ok(())
}

// ── Independent review probes (Z93cU1) ──

#[test]
fn review_probe_choose_batch_ctx_monotonic_on_tight_budget() -> Result<()> {
    let model_bytes = 15_500u64 << 20;
    let draft_bytes = 1_000u64 << 20;
    let ctx = 262_144u32;
    let chunk = 1024u32;

    // Below 24 GiB working set (`reserve_banks = 4`, `fixed + margin ~ 20,903 MiB`,
    // `bank_swa_fixed ~ 955 MiB`, cliff at ~21,858 MiB):
    // 22,000 MiB fits bank reservation (small batch_ctx), while 21,800 MiB (200 MiB LESS RAM!)
    // drops below `bank_swa_fixed` and falls into `(avail / per_extra_tok).min(65_536)`,
    // jumping batch_ctx UP by >10x and starving bank_cache!
    let ctx_larger = batch::choose_batch_ctx_for_budget(
        22_000u64 << 20,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        None,
    )?;
    let ctx_smaller = batch::choose_batch_ctx_for_budget(
        21_800u64 << 20,
        model_bytes,
        ctx,
        chunk,
        draft_bytes,
        true,
        true,
        true,
        4,
        None,
    )?;
    assert!(
        ctx_smaller <= ctx_larger,
        "choose_batch_ctx must be monotonic in working-set budget: smaller budget gave {ctx_smaller} > larger budget {ctx_larger}"
    );
    Ok(())
}

#[test]
fn review_probe_fallback_eviction_clears_stale_slot_bank_affinity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-evict.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::build_with_slots(&g, &gpu, 4608, None, 3, Some(256))?;
    // Force slots (3) > max_banks (2) so the 3rd slot triggers fallback eviction of a pinned bank.
    model.bank_cache.max_banks = 2;

    let conv_a: Vec<u32> = (0..64).map(|i| (1 + (i % 15)) as u32).collect();
    let conv_b: Vec<u32> = (0..64).map(|i| (20 + (i % 15)) as u32).collect();
    let conv_c: Vec<u32> = (0..64).map(|i| (40 + (i % 15)) as u32).collect();

    // Slot 0 owns Bank 0 (conv_a), Slot 1 owns Bank 1 (conv_b).
    let mut r0 = [(0usize, conv_a.as_slice(), None)];
    let (f0, _) = model.prefill_ragged_slots(&gpu, &mut r0)?;
    let mut r1 = [(1usize, conv_b.as_slice(), None)];
    let _ = model.prefill_ragged_slots(&gpu, &mut r1)?;
    assert_eq!(model.slot_banks[0], Some(0));
    assert_eq!(model.slot_banks[1], Some(1));

    // Slot 2 prefills conv_c: all 2 banks are pinned, so fallback evicts oldest (Bank 0).
    let mut r2 = [(2usize, conv_c.as_slice(), None)];
    let _ = model.prefill_ragged_slots(&gpu, &mut r2)?;
    assert_eq!(model.slot_banks[2], Some(0), "slot 2 should own evicted bank 0");
    assert_ne!(
        model.slot_banks[0],
        model.slot_banks[2],
        "evicting bank 0 for slot 2 must clear slot 0's stale affinity to bank 0"
    );

    // If slot 0 now decodes & syncs, it must NOT overwrite conv_c in bank 0!
    let mut s = [None];
    let _ = model.step_batched_slots(&gpu, &[0], &[f0[0]], &[conv_a.len()], &mut s)?;
    let mut conv_a_ext = conv_a.clone();
    conv_a_ext.push(f0[0]);
    model.sync_slot_to_bank(&gpu, 0, &conv_a_ext, 0, false)?;
    assert_eq!(
        model.bank_cache.banks[0].tokens, conv_c,
        "slot 0 syncing after losing bank 0 must not clobber slot 2's bank 0"
    );
    Ok(())
}

#[test]
fn review_probe_sync_wrapped_bank_overwritten_by_unwrapped_prefix_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-wrap-overwrite.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;
    let mut model = Glimmer::build_with_slots_kv(&g, &gpu, 4608, None, 3, Some(256), true)?;
    model.bank_cache.max_banks = 2;
    let swa_ring = model.swa_ring_len();

    // 1. Populate Bank 0 with a wrapped sequence (> swa_ring) so Bank 0's SWA slots 0..137 hold
    //    wrapped tokens [swa_ring .. swa_ring + 137), NOT tokens [0..137)!
    let long_p: Vec<u32> = (0..(swa_ring + 137)).map(|i| ((i * 13 + 3) % 60) as u32).collect();
    let mut r_long = [(0usize, long_p.as_slice(), None)];
    let _ = model.prefill_ragged_slots(&gpu, &mut r_long)?;
    assert_eq!(model.bank_cache.banks.len(), 1);
    assert!(model.bank_cache.banks[0].oldest > 0);

    // 2. Prefill an unwrapped sequence sharing the first 200 tokens of long_p + 40 new tokens
    //    (`len = 240 <= swa_ring, oldest = 0`) on slot 1, and sync it into Bank 0 via affinity Some(0).
    let mut short_p = long_p[..200].to_vec();
    for i in 0..40u32 {
        short_p.push((50 + (i % 10)) as u32);
    }
    let mut r_short = [(1usize, short_p.as_slice(), None)];
    let _ = model.prefill_ragged_slots(&gpu, &mut r_short)?;
    model.sync_kv_region_to_bank(&gpu, 1, &short_p, 0, Some(0), false, false)?;
    assert_eq!(model.bank_cache.banks[0].tokens, short_p);
    assert_eq!(model.bank_cache.banks[0].oldest, 0);

    // Remove any second bank so Slot 2 MUST restore from Bank 0!
    model.bank_cache.banks.truncate(1);

    // 3. Follow-up on Slot 2 restores Bank 0 (`h = 240`, `oldest = 0`).
    let mut followup = short_p.clone();
    followup.extend_from_slice(&[58, 59]);
    let mut r_warm = [(2usize, followup.as_slice(), None)];
    let (warm_first, warm_hits) = model.prefill_ragged_slots(&gpu, &mut r_warm)?;
    assert_eq!(warm_hits, vec![short_p.len()]);

    // Compare against cold eval_logits.
    model.reset();
    let (cold_logits, _) = model.eval_logits(&gpu, &followup)?;
    let cold_tok = sample::argmax(&cold_logits);
    assert_eq!(
        warm_first[0], cold_tok,
        "restoring Bank 0 after wrapped->unwrapped sync diverged from cold prefill (stale wrapped SWA rows in 0..137)"
    );
    Ok(())
}

#[test]
fn review_probe_wrapped_swa_len_le_ring_with_nonzero_oldest_and_draft_invalid_tracking() -> Result<()> {
    let Some(gpu) = hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    if !attn_nax::attn_nax_enabled(&gpu) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy-glimmer-oldest-le-ring.gguf");
    toy_glimmer_multislot(&path)?;
    let g = Gguf::open(&path)?;

    // 1. Verify len <= swa_ring && oldest > 0 (e.g. after spec tree verify writes past swa_ring)
    //    restores cleanly into both another batched slot and c=1 slot 0 for both FP16 and Q8 paged KV,
    //    and rejects hits whose window overlaps overwritten rows [0..oldest).
    for kv_q8 in [false, true] {
        let mut model = Glimmer::build_with_slots_kv(&g, &gpu, 4608, None, 3, Some(256), kv_q8)?;
        model.bank_cache.max_banks = 4;
        let swa_ring = model.swa_ring_len();
        let len = swa_ring - 4;
        let prompt: Vec<u32> = (0..len).map(|i| ((i * 19 + 1) % 60) as u32).collect();

        let mut req = [(1usize, prompt.as_slice(), None)];
        let _ = model.prefill_ragged_slots(&gpu, &mut req)?;
        // Simulate spec tree verify at start = len with tree_size = 16 -> oldest = 12 while len <= swa_ring.
        model.sync_slot_to_bank(&gpu, 1, &prompt, 12, false)?;
        assert_eq!(model.bank_cache.banks[0].oldest, 12);
        assert_eq!(model.bank_cache.banks[0].cap_swa_rows, swa_ring);

        // Short prefix (< WINDOW - 1 + 12 = 2059) must NOT hit bank 0 (rows 0..12 were overwritten).
        let short_branch = prompt[..WINDOW as usize].to_vec();
        let mut r_short = [(2usize, short_branch.as_slice(), None)];
        let (_, short_hits) = model.prefill_ragged_slots(&gpu, &mut r_short)?;
        assert_eq!(short_hits, vec![0], "hit overlapping oldest=12 must be rejected (kv_q8={kv_q8})");

        // Long follow-up at len (window starts at len - 2047 >= 12) MUST hit bank 0 with exact parity!
        let mut followup_c1 = prompt.clone();
        followup_c1.extend_from_slice(&[57, 58]);
        let (warm_c1_logits, c1_hit) = model.eval_logits(&gpu, &followup_c1)?;
        assert_eq!(c1_hit, len, "c=1 slot 0 must restore len<=swa_ring bank with oldest>0 (kv_q8={kv_q8})");

        let mut followup_ms = prompt.clone();
        followup_ms.extend_from_slice(&[55, 56]);
        let mut r_warm = [(2usize, followup_ms.as_slice(), None)];
        let (warm_ms, warm_hits) = model.prefill_ragged_slots(&gpu, &mut r_warm)?;
        assert_eq!(warm_hits, vec![len], "valid hit >= WINDOW - 1 + oldest must restore (kv_q8={kv_q8})");

        model.reset();
        let (cold_c1_logits, _) = model.eval_logits(&gpu, &followup_c1)?;
        let diff = warm_c1_logits.iter().zip(&cold_c1_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "c=1 parity mismatch (kv_q8={kv_q8}): max diff {diff}");

        model.reset();
        let (cold_ms_logits, _) = model.eval_logits(&gpu, &followup_ms)?;
        assert_eq!(warm_ms[0], sample::argmax(&cold_ms_logits), "batched parity mismatch (kv_q8={kv_q8})");
    }

    // 2. Verify advance_prefill_wave records draft_invalid_end when draft_skipped == true and
    //    draft_kv_valid(swa_ring) flips from false to true once swa_ring encoded tokens follow.
    let mut model = Glimmer::build_with_slots_kv(&g, &gpu, 4608, None, 3, Some(256), true)?;
    let swa_ring = model.swa_ring_len();
    let long_p: Vec<u32> = (0..(swa_ring + 256)).map(|i| ((i * 7 + 2) % 60) as u32).collect();
    let mut st = model.begin_prefill_slot(&gpu, 1, &long_p)?;
    assert!(st.draft_kv_valid(swa_ring));
    let w1 = {
        let mut pend = [(&mut st, long_p.as_slice(), None)];
        model.advance_prefill_wave(&gpu, &mut pend, 256)?
    };
    assert!(w1.draft_skipped);
    assert_eq!(st.draft_invalid_end, 256);
    assert!(!st.draft_kv_valid(swa_ring), "draft KV must be marked invalid immediately after skipped wave");
    while st.offset < long_p.len() {
        let mut pend = [(&mut st, long_p.as_slice(), None)];
        let _ = model.advance_prefill_wave(&gpu, &mut pend, 256)?;
    }
    assert!(st.draft_kv_valid(swa_ring), "draft KV must become valid once final swa_ring tokens are encoded");
    Ok(())
}
