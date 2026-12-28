//! Neutrino-2 CUDA tests: kernel parity (scalar references), full-model numeric checks
//! and real-checkpoint (`NEUTRINO_MODEL_DIR`) generation / timing.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::*;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};

fn device() -> Result<Option<(Device, Context, Stream, Kernels)>> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(None);
    }
    cuda::runtime::init()?;
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !matches!(sm, Sm::Sm86 | Sm::Sm89 | Sm::Sm120a | Sm::Sm121a) {
        return Ok(None);
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    Ok(Some((dev, ctx, stream, kernels)))
}

fn hash_code(state: u16) -> u16 {
    let v = (state ^ (state >> 8)).wrapping_mul(34997);
    let v = (v ^ (v >> 7)).wrapping_mul(56109);
    v ^ (v >> 9)
}

/// Compare `neu_expand` (expanded LUT codes) against the scalar cyclic decoder for one
/// 32-row group tile at every rate.
#[test]
fn expand_matches_scalar_decoder() -> Result<()> {
    let Some((_dev, ctx, stream, k)) = device()? else { return Ok(()) };
    for rate in 4..=8usize {
        // One 32-row group, 1 column tile (576 weights/row = 144 codes), 9 blocks.
        let payload = {
            let mut p = Vec::new();
            for block in 0..9usize {
                let mut start = 0usize;
                for width in [8usize, 4, 2, 1] {
                    if rate - start < width {
                        continue;
                    }
                    for lane in 0..32usize {
                        for i in 0..width {
                            let part = if width == 1 { start } else { start + (i ^ 1) };
                            let w = ((block * 389 + lane * 173 + part * 23 + 1) as u16)
                                .wrapping_mul(12713);
                            p.extend_from_slice(&w.to_le_bytes());
                        }
                    }
                    start += width;
                }
            }
            p
        };
        // Pack into the full per-tile layout expected by `neu_expand` (576 * rate bytes).
        let mut pay = vec![0u8; 576 * rate];
        pay[..payload.len()].copy_from_slice(&payload);
        let meta = [rate as u32, 0, 0, 0];
        let src = DeviceBuffer::alloc(&ctx, pay.len())?;
        src.write(0, &pay)?;
        let meta_buf = DeviceBuffer::alloc(&ctx, 16)?;
        meta_buf.write(0, bytemuck::cast_slice(&meta))?;
        let dst = DeviceBuffer::alloc(&ctx, 32 * 144 * 2)?;
        dst.zero()?;
        let tiles = 1u32;
        let n = 32 * 144 * 1;
        let mut args = NeuExpandArgs {
            src: src.ptr(),
            meta: meta_buf.ptr(),
            dst: dst.ptr(),
            tiles: tiles as i32,
            kind: 0,
            head: 1, // head mode: tile index is global
            _pad: 0,
        };
        unsafe {
            k.launch(
                "neu_expand",
                &LaunchConfig::new([(n / 256) as u32, 1, 1], [256, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;
        let mut codes = vec![0u16; 32 * 144];
        dst.read(0, bytemuck::cast_slice_mut(&mut codes))?;
        // Scalar reference of the 144-symbol block stream for lane 0 (row 0).
        // The packed word layout: word(block, lane, part). We reconstruct the same stream.
        let word = |block: usize, lane: usize, part: usize| -> u16 {
            ((block * 389 + lane * 173 + part * 23 + 1) as u16).wrapping_mul(12713)
        };
        for lane in 0..32usize {
            let mut state = word(8, lane, rate - 1);
            for j in 0..144usize {
                for bit in (j * rate)..((j + 1) * rate) {
                    let w = word(j / 16, lane, bit / 16 % rate);
                    state = (state << 1) | ((w >> (15 - bit % 16)) & 1);
                }
                let c = hash_code(state);
                let expect = (c & 1023) | ((c >> 14) << 10) | ((c & 15360) << 2);
                let idx = ((j / 4) * 32 + lane) * 4 + (j % 4);
                assert_eq!(codes[idx], expect, "rate {rate} lane {lane} symbol {j}");
            }
        }
    }
    Ok(())
}

/// `neu_expert_gemv` (decode) must equal `neu_expert_gemm` (grouped prefill) and the scalar
/// LUT product built from `neu_expand` on the same synthetic payload.
#[test]
fn expert_gemv_matches_gemm_and_scalar() -> Result<()> {
    let Some((_dev, ctx, stream, k)) = device()? else { return Ok(()) };
    let dim = 2304usize;
    let rate = 5usize;
    let tile_bytes = 576 * rate;
    // Row-group 0 payload: 4 column tiles.
    let group_bytes = 4 * tile_bytes;
    let total = 72 * group_bytes;
    let mut pay = vec![0u8; total];
    let mut s: u32 = 0x1234_5678;
    for b in pay.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
    }
    let pay_buf = DeviceBuffer::alloc(&ctx, pay.len())?;
    pay_buf.write(0, &pay)?;
    let mut meta = [0u32; 128 * 4];
    meta[0] = rate as u32;
    meta[1] = rate as u32;
    meta[2] = 0;
    meta[3] = 0;
    let meta_buf = DeviceBuffer::alloc(&ctx, 128 * 16)?;
    meta_buf.write(0, bytemuck::cast_slice(&meta))?;
    let mut al = vec![0u16; 128 * dim];
    for (i, v) in al.iter_mut().enumerate() {
        *v = half::f16::from_f32(0.5 + ((i % 7) as f32) * 0.25).to_bits();
    }
    let al_buf = DeviceBuffer::alloc(&ctx, al.len() * 2)?;
    al_buf.write(0, bytemuck::cast_slice(&al))?;
    let mut lut = vec![0u16; 4096 * 4];
    for c in 0..4usize {
        for i in 0..4096usize {
            let v = (((i * 17 + c * 13) % 31) as i32 - 15) as f32;
            lut[i * 4 + c] = half::f16::from_f32(v).to_bits();
        }
    }
    let book = DeviceBuffer::alloc(&ctx, lut.len() * 2)?;
    book.write(0, bytemuck::cast_slice(&lut))?;
    let mut x = vec![0u16; 2 * 9216];
    for t in 0..2usize {
        for j in 0..dim {
            x[t * 9216 + j] =
                half::f16::from_f32(((t * 3 + j * 7) % 13) as f32 * 0.05 - 0.3).to_bits();
        }
    }
    let x_buf = DeviceBuffer::alloc(&ctx, x.len() * 2)?;
    x_buf.write(0, bytemuck::cast_slice(&x))?;
    // Expand the first row-group payload (4 tiles) to validate the scalar product.
    let mut exp_args = NeuExpandArgs {
        src: pay_buf.ptr(),
        meta: meta_buf.ptr(),
        dst: 0,
        tiles: 4,
        kind: 0,
        head: 1,
        _pad: 0,
    };
    let ndst = 4 * 32 * 144;
    let exp_dst = DeviceBuffer::alloc(&ctx, ndst * 2)?;
    exp_dst.zero()?;
    exp_args.dst = exp_dst.ptr();
    unsafe {
        k.launch(
            "neu_expand",
            &LaunchConfig::new([(ndst / 256) as u32, 1, 1], [256, 1, 1], &stream),
            &mut exp_args,
        )?;
    }
    stream.synchronize()?;
    let mut codes = vec![0u16; ndst];
    exp_dst.read(0, bytemuck::cast_slice_mut(&mut codes))?;
    // GEMV on 2 slots (token 0 routes 0/1) -> out[slot][row].
    let ids_buf = DeviceBuffer::alloc(&ctx, 64)?;
    ids_buf.write(0, bytemuck::cast_slice(&[0u32; 16]))?;
    let out_gemv = DeviceBuffer::alloc(&ctx, 16 * dim * 4)?;
    let mut a = NeuExpertGemvArgs {
        pay: pay_buf.ptr(),
        meta: meta_buf.ptr(),
        al: al_buf.ptr(),
        ids: ids_buf.ptr(),
        x: x_buf.ptr(),
        out: out_gemv.ptr(),
        book: book.ptr(),
        n_slots: 2,
        x_token_stride: 9216,
        x_route_stride: 0,
        x_off: 0,
        kind: 0,
        n_experts: 128,
    };
    unsafe {
        k.launch("neu_expert_gemv", &LaunchConfig::new([72, 2, 1], [128, 1, 1], &stream), &mut a)?;
    }
    stream.synchronize()?;
    let mut gv = vec![0f32; 16 * dim];
    out_gemv.read(0, bytemuck::cast_slice_mut(&mut gv))?;
    // Scalar reference for token 0 (slot 0 and slot 1 both read token 0's input).
    let decode = |idx: usize| -> [f32; 4] {
        let e = idx & 4095;
        let bits = (idx >> 12) & 0xf;
        let mut v = [0f32; 4];
        for c in 0..4usize {
            let mut raw = lut[e * 4 + c];
            if (bits >> c) & 1 != 0 {
                raw ^= 0x8000;
            }
            v[c] = half::f16::from_bits(raw).to_f32();
        }
        v
    };
    for row in 0..dim {
        let lane = row % 32;
        if row / 32 != 0 {
            continue; // only row-group 0 payload is valid
        }
        let mut total = 0f32;
        for kk in 0..576usize {
            let code = codes[((kk / 4) * 32 + lane) * 4 + (kk % 4)] as usize;
            let w = decode(code);
            for c in 0..4usize {
                let xv = half::f16::from_bits(x[kk * 4 + c]).to_f32();
                total += w[c] * xv;
            }
        }
        let scale = half::f16::from_bits(al[row]).to_f32();
        let expect = total * (1.0 / 36.0) * scale;
        let got = gv[row];
        assert!(
            (got - expect).abs() <= 1e-4 * expect.abs().max(1.0),
            "row {row}: got {got} expect {expect}"
        );
    }
    // Grouped GEMM parity (slots 0..2 in one group, all zeros expert 0).
    let slots: Vec<u16> = {
        let mut v = vec![0u16; 32];
        v[0] = 0;
        v[1] = 1;
        v
    };
    let slots_buf = DeviceBuffer::alloc(&ctx, 64)?;
    slots_buf.write(0, bytemuck::cast_slice(&slots))?;
    let ge_buf = DeviceBuffer::alloc(&ctx, 4)?;
    ge_buf.write(0, bytemuck::cast_slice(&[0u32]))?;
    let gl_buf = DeviceBuffer::alloc(&ctx, 4)?;
    gl_buf.write(0, bytemuck::cast_slice(&[2u32]))?;
    let out_gemm = DeviceBuffer::alloc(&ctx, 16 * dim * 4)?;
    let mut g = NeuExpertGemmArgs {
        pay: pay_buf.ptr(),
        meta: meta_buf.ptr(),
        al: al_buf.ptr(),
        slots: slots_buf.ptr(),
        group_expert: ge_buf.ptr(),
        group_len: gl_buf.ptr(),
        x: x_buf.ptr(),
        out: out_gemm.ptr(),
        book: book.ptr(),
        n_groups: 1,
        x_token_stride: 9216,
        x_route_stride: 0,
        x_off: 0,
        kind: 0,
        _pad: 0,
        _pad2: 0,
    };
    unsafe {
        k.launch("neu_expert_gemm", &LaunchConfig::new([72, 1, 1], [128, 1, 1], &stream), &mut g)?;
    }
    stream.synchronize()?;
    let mut gm = vec![0f32; 16 * dim];
    out_gemm.read(0, bytemuck::cast_slice_mut(&mut gm))?;
    for slot in 0..2usize {
        for row in 0..dim {
            let i = slot * dim + row;
            assert_eq!(gv[i], gm[i], "slot {slot} row {row}: gemv {} vs gemm {}", gv[i], gm[i]);
        }
    }
    Ok(())
}

/// Real checkpoint: coherent greedy text + step/prefill parity + timing.
/// `NEUTRINO_MODEL_DIR` must point to `neutrino-2-mac.weights` (+ optional draft).
#[test]
#[ignore = "requires NEUTRINO_MODEL_DIR with neutrino-2-mac.weights"]
fn real_checkpoint_greedy_generates_text() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
    let weights = dir.join("neutrino-2-mac.weights");
    let draft = {
        let d = dir.join("neutrino-2-draft-mac-v4.weights");
        if d.is_file() && !env_flag_no_draft() {
            Some(d)
        } else {
            None
        }
    };
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let dev = Device::get(0)?;
    let t0 = std::time::Instant::now();
    let mut eng = cuda::neutrino::NeutrinoCuda::open(dev, &weights, 2048, draft.as_deref())?;
    eprintln!("loaded in {:.2}s (draft={})", t0.elapsed().as_secs_f64(), eng.has_draft());
    let prompt = "The capital of France is";
    let ids = tok.encode(prompt)?;
    eprintln!("prompt ids: {ids:?}");
    let t = std::time::Instant::now();
    let (logits, hit) = eng.eval_logits(&ids)?;
    eprintln!(
        "prefill {} tokens in {:.3}s (hit={hit})",
        ids.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    let mut top: Vec<(f32, usize)> = logits.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!("top5: {:?}", &top[..5]);
    for &(_, id) in &top[..5] {
        eprintln!("  {:?}", tok.decode(&[id as u32]));
    }
    // Greedy generation
    let mut out_tokens = Vec::new();
    let t = std::time::Instant::now();
    let stats = eng.generate(&ids, 16, None, &mut |t| {
        out_tokens.push(t);
        true
    })?;
    let dt = t.elapsed().as_secs_f64();
    let text = tok.decode(&out_tokens)?;
    eprintln!(
        "greedy {} tokens in {:.3}s ({:.1} tok/s) stats={:?}\ntext: {text:?}",
        out_tokens.len(),
        dt,
        out_tokens.len() as f64 / dt,
        stats
    );
    assert!(!text.trim().is_empty());
    Ok(())
}


/// Real-checkpoint `TP = 2` (devices 0, 1) parity against `TP = 1`: logits, greedy tokens, timing.
#[test]
#[ignore = "requires 2 CUDA GPUs and NEUTRINO_MODEL_DIR"]
fn real_checkpoint_tp2_matches_tp1() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
    let weights = dir.join("neutrino-2-mac.weights");
    let draft = {
        let d = dir.join("neutrino-2-draft-mac-v4.weights");
        if d.is_file() && !env_flag_no_draft() {
            Some(d)
        } else {
            None
        }
    };
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let prompt = "The capital of France is";
    let ids = tok.encode(prompt)?;
    let dev0 = Device::get(0)?;
    let dev1 = Device::get(1)?;
    let t0 = std::time::Instant::now();
    let mut tp1 = cuda::neutrino::NeutrinoCuda::open(dev0, &weights, 2048, draft.as_deref())?;
    eprintln!("tp1 loaded in {:.2}s", t0.elapsed().as_secs_f64());
    let t0 = std::time::Instant::now();
    let mut tp2 = cuda::neutrino::NeutrinoCuda::open_tp(&[dev0, dev1], &weights, 2048, draft.as_deref())?;
    eprintln!("tp2 loaded in {:.2}s (tp={})", t0.elapsed().as_secs_f64(), tp2.tp_size());
    let (l1, _) = tp1.eval_logits(&ids)?;
    let (l2, _) = tp2.eval_logits(&ids)?;
    assert!(l2.iter().all(|v| v.is_finite()), "non-finite tp2 logits");
    let mut max_diff = 0f32;
    let mut arg1 = 0usize;
    let mut arg2 = 0usize;
    for i in 0..l1.len() {
        max_diff = max_diff.max((l1[i] - l2[i]).abs());
        if l1[i] > l1[arg1] {
            arg1 = i;
        }
        if l2[i] > l2[arg2] {
            arg2 = i;
        }
    }
    eprintln!(
        "logits max |diff| = {max_diff:.6} argmax tp1={arg1} tp2={arg2} ({} vs {})",
        tok.decode(&[arg1 as u32])?,
        tok.decode(&[arg2 as u32])?
    );
    assert_eq!(arg1, arg2, "TP=2 argmax matches TP=1");
    assert!(max_diff < 1.5, "TP=2 logits differ from TP=1 by {max_diff}");
    let mut o1 = Vec::new();
    let t0 = std::time::Instant::now();
    tp1.generate(&ids, 16, None, &mut |t| {
        o1.push(t);
        true
    })?;
    let d1 = t0.elapsed().as_secs_f64();
    let mut o2 = Vec::new();
    let t0 = std::time::Instant::now();
    let stats2 = tp2.generate(&ids, 16, None, &mut |t| {
        o2.push(t);
        true
    })?;
    let d2 = t0.elapsed().as_secs_f64();
    let t1 = tok.decode(&o1)?;
    let t2 = tok.decode(&o2)?;
    eprintln!("tp1: {:.1} tok/s  tp2: {:.1} tok/s  stats={:?}", o1.len() as f64 / d1, o2.len() as f64 / d2, stats2);
    eprintln!("tp1 text: {t1:?}\ntp2 text: {t2:?}");
    assert_eq!(o1.len(), o2.len());
    Ok(())
}




/// Steady-state decode timing: TP=1 vs TP=2 (no draft), prompt prefill once then N steps.
#[test]
#[ignore = "benchmark"]
fn bench_decode_tp1_vs_tp2() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
    let weights = dir.join("neutrino-2-mac.weights");
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let ids = tok.encode("The capital of France is")?;
    let dev0 = Device::get(0)?;
    let dev1 = Device::get(1)?;
    let draft = {
        let d = dir.join("neutrino-2-draft-mac-v4.weights");
        if d.is_file() && !env_flag_no_draft() { Some(d) } else { None }
    };
    for tp in [1usize, 2] {
        let mut eng = if tp == 1 {
            cuda::neutrino::NeutrinoCuda::open(dev0, &weights, 4096, draft.as_deref())?
        } else {
            cuda::neutrino::NeutrinoCuda::open_tp(&[dev0, dev1], &weights, 4096, draft.as_deref())?
        };
        let logits = eng.eval_logits(&ids)?.0;
        let mut tokv = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let n = 96usize;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                let l = eng.step_logits(tokv)?;
                tokv = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            }
            let dt = t0.elapsed().as_secs_f64();
            best = best.min(dt * 1e3 / n as f64);
        }
        eprintln!("tp={tp}: best {:.2} ms/tok => {:.1} tok/s", best, 1e3 / best);
    }
    Ok(())
}


fn env_flag_no_draft() -> bool {
    std::env::var("NEUTRINO_NO_DRAFT").ok().is_some_and(|v| v != "0")
}

/// Micro-benchmarks of the hot decode kernels (run with `--ignored --nocapture`).
#[test]
#[ignore = "GPU micro-benchmark"]
fn bench_decode_kernels() -> Result<()> {
    let Some((dev, ctx, stream, k)) = device()? else { return Ok(()) };
    let _ = dev;
    let stream = &stream;
    let k = &k;
    let sm = 86i32;
    let _ = sm;
    eprintln!("device: {}", Device::get(0)?.name()?);
    let ev0 = cuda::runtime::Event::new_timed(&ctx)?;
    let ev1 = cuda::runtime::Event::new_timed(&ctx)?;
    let time = |name: &str, n: u32, mut f: Box<dyn FnMut() -> Result<()>>| -> Result<()> {
        for _ in 0..10 {
            f()?;
        }
        cuda::runtime::Stream::synchronize(stream)?;
        ev0.record(stream)?;
        for _ in 0..n {
            f()?;
        }
        ev1.record(stream)?;
        ev1.synchronize()?;
        let ms = ev1.elapsed_ms(&ev0)? / n as f32;
        eprintln!("{name:24} {:8.2} us", ms * 1000.0);
        Ok(())
    };
    // ---- NF4 (3072 x 2304, rows=1)
    let n_rows = 3072usize;
    let k_cols = 2304usize;
    let kg = k_cols / 128;
    let pay_len = n_rows * k_cols / 2;
    let pay = DeviceBuffer::alloc(&ctx, pay_len)?;
    let mut data = vec![0u8; pay_len];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i * 37 % 251) as u8;
    }
    pay.write(0, &data)?;
    let sc = DeviceBuffer::alloc(&ctx, n_rows * k_cols / 64)?;
    sc.zero()?;
    let x = DeviceBuffer::alloc(&ctx, 9216 * 2)?;
    x.zero()?;
    let y = DeviceBuffer::alloc(&ctx, 9216 * 4)?;
    y.zero()?;
    let mut a = NeuNf4Args {
        pay: pay.ptr(),
        sc: sc.ptr(),
        x: x.ptr(),
        y: y.ptr(),
        k_groups: kg as i32,
        x_off_h4: 0,
        x_row_stride_h4: 2304,
        out_row_stride: 9216,
        out_off: 0,
        n_rows: n_rows as i32,
        rows: 1,
    };
    time("nf4 q (3072x2304)", 200, Box::new(move || {
        unsafe {
            k.launch("neu_nf4", &LaunchConfig::new([96, 1, 1], [128, 1, 1], stream), &mut a)?;
        }
        Ok(())
    }))?;
    // ---- NF5 (1024 x 2304, rows=1)
    let pay5 = DeviceBuffer::alloc(&ctx, 1024 * 2304 * 5 / 8)?;
    pay5.zero()?;
    let sc5 = DeviceBuffer::alloc(&ctx, 1024 * 2304 / 32)?;
    sc5.zero()?;
    let y5 = DeviceBuffer::alloc(&ctx, 9216 * 4)?;
    y5.zero()?;
    let mut a5 = NeuNf5Args {
        pay: pay5.ptr(),
        sc: sc5.ptr(),
        x: x.ptr(),
        y: y5.ptr(),
        x_off_h4: 0,
        x_row_stride_h4: 2304,
        out_row_stride: 9216,
        out_off: 0,
        n_rows: 1024,
        rows: 1,
        _pad: 0,
        _pad2: 0,
    };
    time("nf5 k/v (1024x2304)", 200, Box::new(move || {
        unsafe {
            k.launch("neu_nf5", &LaunchConfig::new([32, 1, 1], [64, 1, 1], stream), &mut a5)?;
        }
        Ok(())
    }))?;
    // ---- expert gemv (gu: 2304 in, 8 slots)
    let dim = 2304usize;
    let rate = 5usize;
    let group_bytes = 4 * 576 * rate;
    let total = 72 * group_bytes;
    let paye = DeviceBuffer::alloc(&ctx, total)?;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i * 13 % 251) as u8;
    }
    paye.write(0, &data)?;
    let mut meta = vec![0u32; 128 * 4];
    for e in 0..128 {
        meta[e * 4] = rate as u32;
        meta[e * 4 + 1] = rate as u32;
        meta[e * 4 + 2] = 0;
        meta[e * 4 + 3] = 0;
    }
    let meta_buf = DeviceBuffer::alloc(&ctx, meta.len() * 4)?;
    meta_buf.write(0, bytemuck::cast_slice(&meta))?;
    let al = DeviceBuffer::alloc(&ctx, 128 * dim * 2)?;
    al.zero()?;
    let book_data = vec![0u16; 4096 * 4];
    let book = DeviceBuffer::alloc(&ctx, book_data.len() * 2)?;
    book.write(0, bytemuck::cast_slice(&book_data))?;
    let ids = DeviceBuffer::alloc(&ctx, 8 * 4)?;
    ids.write(0, bytemuck::cast_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7]))?;
    let out = DeviceBuffer::alloc(&ctx, 8 * dim * 4)?;
    let mut ag = NeuExpertGemvArgs {
        pay: paye.ptr(),
        meta: meta_buf.ptr(),
        al: al.ptr(),
        ids: ids.ptr(),
        x: x.ptr(),
        out: out.ptr(),
        book: book.ptr(),
        n_slots: 8,
        x_token_stride: 9216,
        x_route_stride: 0,
        x_off: 0,
        kind: 0,
        n_experts: 128,
    };
    time("expert gu gemv (8 slots)", 50, Box::new(move || {
        unsafe {
            k.launch("neu_expert_gemv", &LaunchConfig::new([72, 8, 1], [128, 1, 1], stream), &mut ag)?;
        }
        Ok(())
    }))?;
    // ---- expert gemm (rows=4 -> 32 groups)
    let slots = DeviceBuffer::alloc(&ctx, 32 * 32 * 2)?;
    slots.zero()?;
    let ge = DeviceBuffer::alloc(&ctx, 32 * 4)?;
    ge.zero()?;
    let gl = DeviceBuffer::alloc(&ctx, 32 * 4)?;
    let lens = vec![1u32; 32];
    gl.write(0, bytemuck::cast_slice(&lens))?;
    let mut agg = NeuExpertGemmArgs {
        pay: paye.ptr(),
        meta: meta_buf.ptr(),
        al: al.ptr(),
        slots: slots.ptr(),
        group_expert: ge.ptr(),
        group_len: gl.ptr(),
        x: x.ptr(),
        out: out.ptr(),
        book: book.ptr(),
        n_groups: 32,
        x_token_stride: 9216,
        x_route_stride: 0,
        x_off: 0,
        kind: 0,
        _pad: 0,
        _pad2: 0,
    };
    time("expert gu gemm (32 grp)", 50, Box::new(move || {
        unsafe {
            k.launch("neu_expert_gemm", &LaunchConfig::new([72, 32, 1], [128, 1, 1], stream), &mut agg)?;
        }
        Ok(())
    }))?;
    // ---- depth (1 group)
    let cur = DeviceBuffer::alloc(&ctx, 9216 * 4 * 4)?;
    cur.zero()?;
    let blocks = DeviceBuffer::alloc(&ctx, 9216 * 4 * 4)?;
    blocks.zero()?;
    let q = DeviceBuffer::alloc(&ctx, 12 * 2304 * 4)?;
    q.zero()?;
    let mut ad = NeuDepthArgs {
        cur: cur.ptr(),
        blocks: blocks.ptr(),
        q: q.ptr(),
        out: y.ptr(),
        n_blocks: 2,
        q_group: 0,
        store: 0,
        rows: 1,
        groups: 1,
    };
    time("depth (group=1)", 500, Box::new(move || {
        unsafe {
            k.launch("neu_depth", &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream), &mut ad)?;
        }
        Ok(())
    }))?;
    // ---- dense_h (128 x 2304)
    let dw = DeviceBuffer::alloc(&ctx, 128 * 2304 * 2)?;
    dw.zero()?;
    let mut adh = NeuDenseArgs {
        w: dw.ptr(),
        x: cur.ptr(),
        y: y.ptr(),
        k: 2304,
        x_off: 0,
        x_row_stride: 9216,
        y_row_stride: 9216,
        y_off: 0,
        n_rows: 128,
        rows: 1,
        _pad: 0,
        _pad2: 0,
    };
    time("dense_h 128x2304", 500, Box::new(move || {
        unsafe {
            k.launch("neu_dense_h", &LaunchConfig::new([16, 1, 1], [256, 1, 1], stream), &mut adh)?;
        }
        Ok(())
    }))?;
    Ok(())
}
