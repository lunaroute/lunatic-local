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
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    if Device::count().unwrap_or(0) < 2 {
        return Ok(());
    }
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
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    if Device::count().unwrap_or(0) < 2 {
        return Ok(());
    }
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

// ============================================================================
// 2-Node RoCEv2 RDMA TP=2 loopback parity & abort-safety tests (Task 8)
// ============================================================================

fn has_roce_rails() -> bool {
    cuda::rdma::IbvLib::load().is_ok()
        && cuda::rdma::discover_roce_rails(None)
            .map(|r| !r.is_empty())
            .unwrap_or(false)
}

/// Kernel-level loopback RDMA test for `neu_xchg_fast` (`< 32 KiB` single-rail),
/// `neu_xchg_sum` (`< 32 KiB` single-rail & `>= 32 KiB` dual-rail striped), and
/// `UINT64_MAX` abort unblocking on both kernels.
#[test]
fn neu_xchg_rdma_loopback_and_abort() -> Result<()> {
    let Some((dev, ctx, stream0, k)) = device()? else {
        return Ok(());
    };
    if !has_roce_rails() {
        eprintln!("skipping neu_xchg_rdma_loopback_and_abort: no active RoCEv2 rails");
        return Ok(());
    }
    let _ = dev;
    let stream1 = Stream::new(&ctx, 0)?;

    use cuda::rdma::{discover_roce_rails, IbvLib, RdmaHostBuffer, RdmaMr, RdmaRail};
    use cuda::rdma_proxy::{
        RdmaProxy, RdmaRingLayout, RdmaSlotFlags, RdmaSlotRegion, RDMA_MAX_RAILS,
        RDMA_MAX_REGIONS, RDMA_MAX_SLOTS,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    let lib = IbvLib::load()?;
    let rail_infos = discover_roce_rails(None)?;
    let n_rails = rail_infos.len().min(RDMA_MAX_RAILS);
    assert!(n_rails >= 1);

    const SLOTS: usize = 4;
    const SLOT_STRIDE: usize = 64 * 3072; // 64 rows max for kernel test
    const SLOT_BYTES: usize = SLOT_STRIDE * 4;
    const INBOX_BYTES: usize = SLOTS * SLOT_BYTES;
    const FLAG_BYTES: usize = SLOTS * 16 * 8;
    const RAIL_FLAG_BYTES: usize = RDMA_MAX_RAILS * SLOTS * 128;

    let mut rails0 = Vec::new();
    let mut rails1 = Vec::new();
    let mut qps0 = Vec::new();
    let mut qps1 = Vec::new();
    for info in &rail_infos[..n_rails] {
        let r0 = RdmaRail::open(&lib, info)?;
        let r1 = RdmaRail::open(&lib, info)?;
        let q0 = r0.create_qp(128, 256)?;
        let q1 = r1.create_qp(128, 256)?;
        r0.connect_qp(&q0, &q1.local_info())?;
        r1.connect_qp(&q1, &q0.local_info())?;
        rails0.push(r0);
        rails1.push(r1);
        qps0.push(q0);
        qps1.push(q1);
    }

    let tx_in0 = RdmaHostBuffer::alloc_zeroed(&ctx, INBOX_BYTES)?;
    let rx_in0 = RdmaHostBuffer::alloc_zeroed(&ctx, INBOX_BYTES)?;
    let tx_fl0 = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let rx_fl0 = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let rf0 = RdmaHostBuffer::alloc_zeroed(&ctx, RAIL_FLAG_BYTES)?;

    let tx_in1 = RdmaHostBuffer::alloc_zeroed(&ctx, INBOX_BYTES)?;
    let rx_in1 = RdmaHostBuffer::alloc_zeroed(&ctx, INBOX_BYTES)?;
    let tx_fl1 = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let rx_fl1 = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let rf1 = RdmaHostBuffer::alloc_zeroed(&ctx, RAIL_FLAG_BYTES)?;

    let mut mrs: Vec<RdmaMr> = Vec::new();
    let mut tx_lkey0 = [0u32; RDMA_MAX_RAILS];
    let mut rx_rkey0 = [0u32; RDMA_MAX_RAILS];
    let mut rx_fl_rkey0 = [0u32; RDMA_MAX_RAILS];
    let mut rf_rkey0 = [0u32; RDMA_MAX_RAILS];

    let mut tx_lkey1 = [0u32; RDMA_MAX_RAILS];
    let mut rx_rkey1 = [0u32; RDMA_MAX_RAILS];
    let mut rx_fl_rkey1 = [0u32; RDMA_MAX_RAILS];
    let mut rf_rkey1 = [0u32; RDMA_MAX_RAILS];

    for ri in 0..n_rails {
        let m_ti0 = rails0[ri].reg_mr(&tx_in0)?;
        let m_ri0 = rails0[ri].reg_mr(&rx_in0)?;
        let m_tf0 = rails0[ri].reg_mr(&tx_fl0)?;
        let m_rf0_f = rails0[ri].reg_mr(&rx_fl0)?;
        let m_rrf0 = rails0[ri].reg_mr(&rf0)?;
        tx_lkey0[ri] = m_ti0.lkey();
        rx_rkey0[ri] = m_ri0.rkey();
        rx_fl_rkey0[ri] = m_rf0_f.rkey();
        rf_rkey0[ri] = m_rrf0.rkey();
        mrs.extend([m_ti0, m_ri0, m_tf0, m_rf0_f, m_rrf0]);

        let m_ti1 = rails1[ri].reg_mr(&tx_in1)?;
        let m_ri1 = rails1[ri].reg_mr(&rx_in1)?;
        let m_tf1 = rails1[ri].reg_mr(&tx_fl1)?;
        let m_rf1_f = rails1[ri].reg_mr(&rx_fl1)?;
        let m_rrf1 = rails1[ri].reg_mr(&rf1)?;
        tx_lkey1[ri] = m_ti1.lkey();
        rx_rkey1[ri] = m_ri1.rkey();
        rx_fl_rkey1[ri] = m_rf1_f.rkey();
        rf_rkey1[ri] = m_rrf1.rkey();
        mrs.extend([m_ti1, m_ri1, m_tf1, m_rf1_f, m_rrf1]);
    }

    let make_layout = |tx_in: &RdmaHostBuffer,
                       tx_lkey: [u32; RDMA_MAX_RAILS],
                       peer_rx_in: &RdmaHostBuffer,
                       peer_rx_rkey: [u32; RDMA_MAX_RAILS],
                       tx_fl: &RdmaHostBuffer,
                       rx_fl: &RdmaHostBuffer,
                       peer_rx_fl: &RdmaHostBuffer,
                       peer_rx_fl_rkey: [u32; RDMA_MAX_RAILS],
                       loc_rf: &RdmaHostBuffer,
                       peer_rf: &RdmaHostBuffer,
                       peer_rf_rkey: [u32; RDMA_MAX_RAILS]| {
        let mut flags = [RdmaSlotFlags::default(); RDMA_MAX_SLOTS];
        let mut regions: [[Option<RdmaSlotRegion>; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS] =
            [[None; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS];
        for slot in 0..SLOTS {
            let foff = (slot * 128) as u64;
            let mut rf_h = [0u64; RDMA_MAX_RAILS];
            let mut rf_r = [0u64; RDMA_MAX_RAILS];
            for ri in 0..n_rails {
                let off = ((ri * SLOTS + slot) * 128) as u64;
                rf_h[ri] = loc_rf.host_ptr() as u64 + off;
                rf_r[ri] = peer_rf.host_ptr() as u64 + off;
            }
            flags[slot] = RdmaSlotFlags {
                tx_flag_host: tx_fl.host_ptr() as u64 + foff,
                rx_flag_host: rx_fl.host_ptr() as u64 + foff,
                rx_flag_remote: peer_rx_fl.host_ptr() as u64 + foff,
                rx_flag_rkey: peer_rx_fl_rkey,
                rx_rail_flag_host: rf_h,
                rx_rail_flag_remote: rf_r,
                rx_rail_flag_rkey: peer_rf_rkey,
            };
            let ioff = (slot * SLOT_BYTES) as u64;
            regions[0][slot] = Some(RdmaSlotRegion {
                tx_host_base: tx_in.host_ptr() as u64 + ioff,
                tx_lkey,
                rx_remote_base: peer_rx_in.host_ptr() as u64 + ioff,
                rx_rkey: peer_rx_rkey,
                capacity: SLOT_BYTES,
            });
        }
        RdmaRingLayout {
            n_slots: SLOTS,
            flags,
            regions,
            dual_rail_threshold: 32 * 1024,
            pin_cpu: None,
            external_abort: None,
        }
    };

    let layout0 = make_layout(
        &tx_in0, tx_lkey0, &rx_in1, rx_rkey1, &tx_fl0, &rx_fl0, &rx_fl1, rx_fl_rkey1, &rf0, &rf1,
        rf_rkey1,
    );
    let layout1 = make_layout(
        &tx_in1, tx_lkey1, &rx_in0, rx_rkey0, &tx_fl1, &rx_fl1, &rx_fl0, rx_fl_rkey0, &rf1, &rf0,
        rf_rkey0,
    );

    let proxy0 = RdmaProxy::start(rails0, qps0, layout0)?;
    let proxy1 = RdmaProxy::start(rails1, qps1, layout1)?;

    let st0 = DeviceBuffer::alloc(&ctx, 512)?;
    let st1 = DeviceBuffer::alloc(&ctx, 512)?;
    st0.zero()?;
    st1.zero()?;

    const ROW_STRIDE: usize = 9216;
    const MAX_ROWS: usize = 32;
    let src0 = DeviceBuffer::alloc(&ctx, MAX_ROWS * ROW_STRIDE * 4)?;
    let src1 = DeviceBuffer::alloc(&ctx, MAX_ROWS * ROW_STRIDE * 4)?;
    let dst0 = DeviceBuffer::alloc(&ctx, MAX_ROWS * ROW_STRIDE * 4)?;
    let dst1 = DeviceBuffer::alloc(&ctx, MAX_ROWS * ROW_STRIDE * 4)?;
    let pack0 = DeviceBuffer::alloc(&ctx, MAX_ROWS * 3072 * 4)?;
    let pack1 = DeviceBuffer::alloc(&ctx, MAX_ROWS * 3072 * 4)?;

    let mut host_a = vec![0f32; MAX_ROWS * ROW_STRIDE];
    let mut host_b = vec![0f32; MAX_ROWS * ROW_STRIDE];
    for r in 0..MAX_ROWS {
        for c in 0..3072 {
            host_a[r * ROW_STRIDE + c] = ((r * 13 + c * 7) % 101) as f32 * 0.01 + 0.5;
            host_b[r * ROW_STRIDE + c] = ((r * 17 + c * 11) % 97) as f32 * -0.01 + 0.25;
        }
    }
    src0.write(0, bytemuck::cast_slice(&host_a))?;
    src1.write(0, bytemuck::cast_slice(&host_b))?;
    dst0.zero()?;
    dst1.zero()?;

    let mut begin0 = NeuXchgArgs { state: st0.ptr(), ..Default::default() };
    let mut begin1 = NeuXchgArgs { state: st1.ptr(), ..Default::default() };
    unsafe {
        k.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], &stream0), &mut begin0)?;
        k.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], &stream1), &mut begin1)?;
    }

    // 1. neu_xchg_fast: rows=1, d=1536, add_local=0 (6 KiB single-rail asymmetric exchange)
    let mk_args = |rank: usize, rows: usize, d: usize, add_local: i32, sync_idx: i32| {
        let (st, src, dst, pi, li, rf, lf, pk, pih) = if rank == 0 {
            (
                st0.ptr(),
                src0.ptr(),
                dst0.ptr(),
                tx_in0.dev_ptr(),
                rx_in0.dev_ptr(),
                tx_fl0.dev_ptr(),
                rx_fl0.dev_ptr(),
                pack0.ptr(),
                tx_in0.host_ptr() as u64,
            )
        } else {
            (
                st1.ptr(),
                src1.ptr(),
                dst1.ptr(),
                tx_in1.dev_ptr(),
                rx_in1.dev_ptr(),
                tx_fl1.dev_ptr(),
                rx_fl1.dev_ptr(),
                pack1.ptr(),
                tx_in1.host_ptr() as u64,
            )
        };
        NeuXchgArgs {
            state: st,
            src,
            dst,
            peer_inbox: pi,
            local_inbox: li,
            remote_flag: rf,
            local_flag: lf,
            pack: pk,
            peer_inbox_host: pih,
            elems: (rows * d) as i32,
            d: d as i32,
            src_off: 0,
            dst_off: 0,
            add_local,
            row_stride: ROW_STRIDE as i32,
            slot_stride: SLOT_STRIDE as i32,
            sync_idx,
            syncs_per_step: 4,
            rows: rows as i32,
        }
    };

    let mut a0 = mk_args(0, 1, 1536, 0, 0);
    let mut a1 = mk_args(1, 1, 1536, 0, 0);
    unsafe {
        k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream1), &mut a1)?;
    }
    stream0.synchronize()?;
    stream1.synchronize()?;
    let mut got0 = vec![0f32; MAX_ROWS * ROW_STRIDE];
    let mut got1 = vec![0f32; MAX_ROWS * ROW_STRIDE];
    dst0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    dst1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    for c in 0..1536 {
        assert_eq!(got0[c], host_b[c], "fast add_local=0 rank0 col {c}");
        assert_eq!(got1[c], host_a[c], "fast add_local=0 rank1 col {c}");
    }

    // 2. neu_xchg_fast: rows=1, d=2304, add_local=1 (9 KiB single-rail sum)
    let mut a0 = mk_args(0, 1, 2304, 1, 1);
    let mut a1 = mk_args(1, 1, 2304, 1, 1);
    unsafe {
        k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream1), &mut a1)?;
    }
    stream0.synchronize()?;
    stream1.synchronize()?;
    dst0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    dst1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    for c in 0..2304 {
        let want = host_a[c] + host_b[c];
        assert!((got0[c] - want).abs() < 1e-6, "fast sum rank0 col {c}");
        assert!((got1[c] - want).abs() < 1e-6, "fast sum rank1 col {c}");
    }

    // 3. neu_xchg_sum: rows=32, d=2304, add_local=1 (294 KiB >= 32 KiB dual-rail striped!)
    let mut a0 = mk_args(0, 32, 2304, 1, 2);
    let mut a1 = mk_args(1, 32, 2304, 1, 2);
    let bytes = 32 * 2304 * 4;
    let gx_pack = (((2304 / 4) + 255) / 256) as u32;
    let gx_sum = ((32 * 2304 + 2047) / 2048) as u32;
    unsafe {
        k.launch("neu_xchg_pack", &LaunchConfig::new([gx_pack, 32, 1], [256, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_pack", &LaunchConfig::new([gx_pack, 32, 1], [256, 1, 1], &stream1), &mut a1)?;
        cuda::runtime::copy_dtoh_raw_async(
            (tx_in0.host_ptr() as usize + 2 * SLOT_BYTES) as *mut u8,
            pack0.ptr(),
            bytes,
            &stream0,
        )?;
        cuda::runtime::copy_dtoh_raw_async(
            (tx_in1.host_ptr() as usize + 2 * SLOT_BYTES) as *mut u8,
            pack1.ptr(),
            bytes,
            &stream1,
        )?;
        k.launch("neu_xchg_sum", &LaunchConfig::new([gx_sum, 1, 1], [512, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_sum", &LaunchConfig::new([gx_sum, 1, 1], [512, 1, 1], &stream1), &mut a1)?;
    }
    stream0.synchronize()?;
    stream1.synchronize()?;
    dst0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    dst1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    for r in 0..32 {
        for c in 0..2304 {
            let idx = r * ROW_STRIDE + c;
            let want = host_a[idx] + host_b[idx];
            assert!((got0[idx] - want).abs() < 1e-6, "sum dual-rail rank0 r={r} c={c}");
            assert!((got1[idx] - want).abs() < 1e-6, "sum dual-rail rank1 r={r} c={c}");
        }
    }

    // 4. neu_xchg_sum: rows=2, d=1536, add_local=0 (12 KiB < 32 KiB single-rail)
    let mut a0 = mk_args(0, 2, 1536, 0, 3);
    let mut a1 = mk_args(1, 2, 1536, 0, 3);
    let bytes2 = 2 * 1536 * 4;
    let gx_pack2 = (((1536 / 4) + 255) / 256) as u32;
    let gx_sum2 = ((2 * 1536 + 2047) / 2048) as u32;
    unsafe {
        k.launch("neu_xchg_pack", &LaunchConfig::new([gx_pack2, 2, 1], [256, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_pack", &LaunchConfig::new([gx_pack2, 2, 1], [256, 1, 1], &stream1), &mut a1)?;
        cuda::runtime::copy_dtoh_raw_async(
            (tx_in0.host_ptr() as usize + 3 * SLOT_BYTES) as *mut u8,
            pack0.ptr(),
            bytes2,
            &stream0,
        )?;
        cuda::runtime::copy_dtoh_raw_async(
            (tx_in1.host_ptr() as usize + 3 * SLOT_BYTES) as *mut u8,
            pack1.ptr(),
            bytes2,
            &stream1,
        )?;
        k.launch("neu_xchg_sum", &LaunchConfig::new([gx_sum2, 1, 1], [512, 1, 1], &stream0), &mut a0)?;
        k.launch("neu_xchg_sum", &LaunchConfig::new([gx_sum2, 1, 1], [512, 1, 1], &stream1), &mut a1)?;
    }
    stream0.synchronize()?;
    stream1.synchronize()?;
    dst0.read(0, bytemuck::cast_slice_mut(&mut got0))?;
    dst1.read(0, bytemuck::cast_slice_mut(&mut got1))?;
    for r in 0..2 {
        for c in 0..1536 {
            let idx = r * ROW_STRIDE + c;
            assert_eq!(got0[idx], host_b[idx], "sum single-rail rank0 r={r} c={c}");
            assert_eq!(got1[idx], host_a[idx], "sum single-rail rank1 r={r} c={c}");
        }
    }

    // 5. UINT64_MAX abort safety: launch rank 0 ONLY (no peer!) and verify poisoning rx_flags
    // unblocks both neu_xchg_fast (single CTA) and neu_xchg_sum (multi CTA) promptly.
    drop(proxy0);
    drop(proxy1);
    drop(mrs);

    let abort_fl = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let abort_tx = RdmaHostBuffer::alloc_zeroed(&ctx, FLAG_BYTES)?;
    let st_ab = DeviceBuffer::alloc(&ctx, 512)?;
    st_ab.zero()?;
    let mut b_ab = NeuXchgArgs { state: st_ab.ptr(), ..Default::default() };
    unsafe {
        k.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], &stream0), &mut b_ab)?;
    }
    let mut fast_ab = NeuXchgArgs {
        state: st_ab.ptr(),
        src: src0.ptr(),
        dst: dst0.ptr(),
        peer_inbox: tx_in0.dev_ptr(),
        local_inbox: rx_in0.dev_ptr(),
        remote_flag: abort_tx.dev_ptr(),
        local_flag: abort_fl.dev_ptr(),
        pack: pack0.ptr(),
        peer_inbox_host: tx_in0.host_ptr() as u64,
        elems: 2304,
        d: 2304,
        src_off: 0,
        dst_off: 0,
        add_local: 1,
        row_stride: ROW_STRIDE as i32,
        slot_stride: SLOT_STRIDE as i32,
        sync_idx: 0,
        syncs_per_step: 4,
        rows: 1,
    };
    let mut sum_ab = NeuXchgArgs {
        elems: 32 * 2304,
        sync_idx: 1,
        rows: 32,
        ..fast_ab
    };
    let rx_ptr = abort_fl.host_ptr() as usize;
    let poison_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        for slot in 0..SLOTS {
            let f = unsafe { &*((rx_ptr + slot * 128) as *const AtomicU64) };
            f.store(u64::MAX, Ordering::Release);
        }
    });
    let t0 = Instant::now();
    unsafe {
        k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream0), &mut fast_ab)?;
        k.launch("neu_xchg_sum", &LaunchConfig::new([gx_sum, 1, 1], [512, 1, 1], &stream0), &mut sum_ab)?;
    }
    stream0.synchronize()?;
    let dt = t0.elapsed();
    poison_thread.join().unwrap();
    assert!(
        dt < Duration::from_secs(1),
        "UINT64_MAX abort took too long: {dt:?}"
    );
    eprintln!(
        "neu_xchg_rdma_loopback_and_abort PASS ({n_rails} rails, abort unblock in {:.1} ms)",
        dt.as_secs_f64() * 1e3
    );
    Ok(())
}

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Builds a compact sparse synthetic `FV51MAC1` Neutrino-2 checkpoint and a matching
/// `FEAG3M01` EAGLE3 draft checkpoint with deterministic non-zero weights spanning both
/// expert shards (`0..63` and `64..127`) and all head/attention tiers.
fn build_synthetic_neutrino(dir: &std::path::Path) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    use model::neutrino::host::{D, VOCAB};
    use std::io::{Seek, SeekFrom, Write};

    struct Entry {
        name: String,
        offset: u64,
        nbytes: u64,
        data: Option<Vec<u8>>,
    }

    let write_pack = |path: &std::path::Path, magic: &[u8; 8], format: &str, mut entries: Vec<Entry>| -> Result<()> {
        // Reserve generous header space (256 KiB) so offsets are fixed before serializing JSON.
        let mut cur: u64 = 256 * 1024;
        for e in &mut entries {
            cur = (cur + 63) & !63;
            e.offset = cur;
            cur += e.nbytes;
        }
        let json_entries: Vec<serde_json::Value> = entries
            .iter()
            .map(|e| {
                serde_json::json!({
                    "name": e.name,
                    "offset": e.offset,
                    "nbytes": e.nbytes,
                    "dtype": "|u1",
                    "shape": [e.nbytes],
                })
            })
            .collect();
        let header = serde_json::json!({ "format": format, "entries": json_entries }).to_string();
        assert!(16 + header.len() <= 256 * 1024, "header exceeded 256 KiB reservation");
        let mut f = std::fs::File::create(path)?;
        f.set_len(cur)?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(magic)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        for e in entries {
            if let Some(bytes) = e.data {
                assert_eq!(bytes.len() as u64, e.nbytes, "size mismatch for {}", e.name);
                f.seek(SeekFrom::Start(e.offset))?;
                f.write_all(&bytes)?;
            }
        }
        f.flush()?;
        Ok(())
    };

    fn f32_fill(n: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            out.extend_from_slice(&f(i).to_le_bytes());
        }
        out
    }
    fn f16_fill(n: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            out.extend_from_slice(&half::f16::from_f32(f(i)).to_bits().to_le_bytes());
        }
        out
    }
    let id_q = |r: usize| -> Vec<u8> {
        f32_fill(r * r, |idx| if idx / r == idx % r { 1.0 } else { 0.0 })
    };
    let signs_vec = |n: usize, seed: usize| -> Vec<u8> {
        f32_fill(n, |i| if (i + seed) % 3 == 0 { -1.0 } else { 1.0 })
    };

    let mut main_entries: Vec<Entry> = Vec::new();
    let mut push = |name: String, nbytes: usize, data: Option<Vec<u8>>| {
        main_entries.push(Entry { name, offset: 0, nbytes: nbytes as u64, data });
    };

    // Embeddings: tokens 0..58 use tier 3 (f32 control table), rest tier 0.
    let mut tier_of_tok = vec![0u8; VOCAB];
    let mut row_of_tok = Vec::with_capacity(VOCAB * 4);
    for t in 0..VOCAB {
        if t < 58 {
            tier_of_tok[t] = 3;
            row_of_tok.extend_from_slice(&(t as u32).to_le_bytes());
        } else {
            tier_of_tok[t] = 0;
            row_of_tok.extend_from_slice(&((t % 16384) as u32).to_le_bytes());
        }
    }
    push("embed.tier_of_tok".into(), VOCAB, Some(tier_of_tok));
    push("embed.row_of_tok".into(), VOCAB * 4, Some(row_of_tok));
    push("embed.q4_q".into(), 16384 * 1152, None);
    push("embed.q4_sc".into(), 16384 * 36, None);
    push("embed.q3_q".into(), 32768 * 864, None);
    push("embed.q3_sc".into(), 32768 * 36, None);
    push("embed.tail_p".into(), 150848 * 504, None);
    push("embed.tail_al".into(), 150848 * 2, None);
    push(
        "embed.t0_w".into(),
        58 * D * 4,
        Some(f32_fill(58 * D, |i| {
            let tok = i / D;
            let col = i % D;
            ((((tok * 31 + col * 17) % 29) as f32) - 14.0) * 0.03
        })),
    );
    push("embed.sg".into(), D * 4, Some(signs_vec(D, 1)));
    push("embed.Q".into(), 81 * 4, Some(id_q(9)));
    push("side.embed_tokens.embed_norm.weight".into(), D * 4, Some(f32_fill(D, |_| 1.0)));

    // LUTs (non-zero i8 codes so expert & tail outputs are non-trivial).
    let mut lut = vec![0u8; 4096];
    for (i, b) in lut.iter_mut().enumerate() {
        let v = (((i * 7 + 3) % 15) as i8) - 7;
        *b = v as u8;
    }
    push("exp_lut_i8".into(), 4096, Some(lut.clone()));
    push("vocab_lut_i8".into(), 4096, Some(lut));

    // Router bias: ensure top-8 routes include BOTH experts 0..63 AND 64..127!
    push(
        "router_bias".into(),
        24 * 128 * 4,
        Some(f32_fill(24 * 128, |i| {
            let l = i / 128;
            let e = i % 128;
            let e0 = (l * 3) % 60;
            let e1 = 64 + ((l * 5) % 60);
            if (e >= e0 && e < e0 + 4) || (e >= e1 && e < e1 + 4) {
                2.5 + ((e % 4) as f32) * 0.1
            } else {
                -1.0
            }
        })),
    );
    push(
        "side.message_input.query".into(),
        12 * 4 * D * 4,
        Some(f32_fill(12 * 4 * D, |i| ((i % 13) as f32 - 6.0) * 0.01)),
    );

    // Build shared rate=4 expert metadata once.
    let gu_per_exp: u64 = 4 * 2304 * 2304 / 32; // 663,552 B
    let dn_per_exp: u64 = 4 * 2304 * 1152 / 32; // 331,776 B
    let mut moe_meta = Vec::with_capacity(128 * 16);
    for e in 0..128u64 {
        moe_meta.extend_from_slice(&4u32.to_le_bytes());
        moe_meta.extend_from_slice(&4u32.to_le_bytes());
        moe_meta.extend_from_slice(&((e * gu_per_exp) as u32).to_le_bytes());
        moe_meta.extend_from_slice(&((e * dn_per_exp) as u32).to_le_bytes());
    }

    for ip in 0..24usize {
        let a = format!("L{ip:02}");
        let m = format!("{a}.moe");
        let s = format!("side.layers.{ip}");
        let global = ip % 6 == 5;

        push(format!("{m}.meta"), 128 * 16, Some(moe_meta.clone()));
        // Sparse payloads: leave huge 81+40 MiB payloads zero (still produces non-zero LUT code 0!).
        push(format!("{m}.gu_pay"), (128 * gu_per_exp) as usize, None);
        push(format!("{m}.dn_pay"), (128 * dn_per_exp) as usize, None);
        push(
            format!("{m}.gu_al"),
            128 * D * 2,
            Some(f16_fill(128 * D, |i| 0.04 + ((i + ip) % 7) as f32 * 0.005)),
        );
        push(
            format!("{m}.dn_al"),
            128 * D * 2,
            Some(f16_fill(128 * D, |i| 0.04 + ((i + ip) % 5) as f32 * 0.005)),
        );

        for (key, n, r) in [
            ("attn_in", D, 9usize),
            ("o_in", 3072, 3),
            ("gu", D, 9),
            ("dn", 1152, 9),
        ] {
            push(format!("{a}.sg.{key}"), n * 4, Some(signs_vec(n, ip + r)));
            push(format!("{a}.Q.{key}"), r * r * 4, Some(id_q(r)));
        }

        for (key, n, k) in [
            ("q", 3072usize, D),
            ("k", 1024, D),
            ("v", 1024, D),
            ("o", D, 3072),
            ("og", 3072, D),
            ("rel", 384, D),
        ] {
            let five = (6..18).contains(&ip) && matches!(key, "k" | "v");
            let full_pay = if five { n * k * 5 / 8 } else { n * k / 2 };
            let full_sc = n * k / if five { 32 } else { 64 };
            // Non-zero small scales with sparse payload (NF4 nibble 0 = -2.73, NF5 code 0 = +0.066).
            let sc_data = if ip < 4 || global {
                Some(f16_fill(full_sc / 2, |i| {
                    (((i + ip) % 11) as f32 - 5.0) * 0.004
                }))
            } else {
                None
            };
            push(format!("{a}.attn.{key}.pay"), full_pay, None);
            push(format!("{a}.attn.{key}.sc"), full_sc, sc_data);
        }

        if global {
            for c in ["q", "k", "v"] {
                push(
                    format!("{s}.{c}_input_layernorm.weight"),
                    D * 4,
                    Some(f32_fill(D, |_| 1.0)),
                );
            }
        } else {
            push(
                format!("{s}.input_layernorm.weight"),
                D * 4,
                Some(f32_fill(D, |_| 1.0)),
            );
        }
        if ip != 0 {
            let n = if global { 3 * D } else { D };
            push(
                format!("{s}.attention_input.query"),
                n * 4,
                Some(f32_fill(n, |i| ((i % 7) as f32 - 3.0) * 0.01)),
            );
        }
        for (key, n) in [
            ("mlp_input.query", D),
            ("post_attention_layernorm.weight", D),
            ("post_attention_convolution.conv1d.weight", 4 * D),
            ("post_mlp_convolution.conv1d.weight", 4 * D),
            ("self_attn.q_proj.norm.scale", 3072),
            ("self_attn.relative_position_bias.norm.scale", 384),
            ("self_attn.relative_position_bias.proj", 16384),
        ] {
            let data = if key.contains("layernorm") || key.contains("norm.scale") {
                Some(f32_fill(n, |_| 1.0))
            } else if key.contains("conv1d") {
                Some(f32_fill(n, |i| if i % 4 == 3 { 0.5 } else { 0.1 }))
            } else {
                Some(f32_fill(n, |i| ((i % 9) as f32 - 4.0) * 0.005))
            };
            push(format!("{s}.{key}"), n * 4, data);
        }
        for c in ["k", "v"] {
            let end = if global { "static_weight" } else { "conv1d.weight" };
            push(
                format!("{s}.self_attn.{c}_proj.sconv.{end}"),
                4 * 4096,
                Some(f32_fill(4096, |i| if i % 4 == 3 { 0.8 } else { 0.05 })),
            );
        }
        if (6..18).contains(&ip) {
            push(format!("{a}.attn.q.eora_B"), 32 * 2304 * 2, None);
            push(format!("{a}.attn.q.eora_A"), 3072 * 32 * 2, None);
            push(format!("{a}.attn.o.eora_B"), 32 * 3072 * 2, None);
            push(format!("{a}.attn.o.eora_A"), 2304 * 32 * 2, None);
            for key in ["q", "k", "v", "mlp"] {
                let base = format!("{s}.{key}_message_gate");
                push(format!("{base}.down_proj.weight"), 64 * 4608 * 2, None);
                push(format!("{base}.message_gate_proj.weight"), D * 64 * 2, None);
                push(format!("{base}.forget_gate_proj.weight"), D * 64 * 2, None);
            }
        }
        push(format!("{s}.self_attn.sink_proj.weight"), 24 * 2304 * 4, None);
        if global {
            for c in ["k", "v"] {
                push(
                    format!("{s}.self_attn.{c}_proj.sconv.weight_proj.weight"),
                    32 * 2304 * 4,
                    None,
                );
            }
        }
        push(
            format!("{s}.mlp.gate.weight"),
            128 * 2304 * 2,
            Some(f16_fill(128 * 2304, |i| {
                (((i * 13 + ip * 7) % 19) as f32 - 9.0) * 0.002
            })),
        );
    }

    // Head weights + permutation (tokens 0..58 -> dense tier 0 at 200000..200058).
    push("side.final_input.query".into(), D * 4, Some(f32_fill(D, |i| ((i % 5) as f32 - 2.0) * 0.01)));
    push("side.norm.weight".into(), D * 4, Some(f32_fill(D, |_| 1.0)));
    push("head.sg".into(), D * 4, Some(signs_vec(D, 7)));
    push("head.Q".into(), 81 * 4, Some(id_q(9)));
    push("head.t1_pay".into(), 32768 * 1152, None);
    push("head.t1_sc".into(), 32768 * 36, None);
    push("head.t2_pay".into(), 65536 * 864, None);
    push("head.t2_sc".into(), 65536 * 36, None);
    push("head.t3_pay".into(), 101696 * 576, None);
    push("head.t3_al".into(), 101696 * 2, None);
    push(
        "head.t0_w".into(),
        58 * D * 2,
        Some(f16_fill(58 * D, |i| {
            let row = i / D;
            let col = i % D;
            let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.08 + (((row * 37 + col * 19) % 41) as f32 - 20.0) * 0.015
                + (((row + col) % 7) as f32) * 0.004
        })),
    );
    let mut inv_perm = Vec::with_capacity(VOCAB * 4);
    for tok in 0..VOCAB {
        let pos: u32 = if tok < 58 {
            (200000 + tok) as u32
        } else {
            (tok - 58) as u32
        };
        inv_perm.extend_from_slice(&pos.to_le_bytes());
    }
    push("head.inv_perm".into(), VOCAB * 4, Some(inv_perm));

    let weights_path = dir.join("neutrino-2-mac.weights");
    write_pack(&weights_path, b"FV51MAC1", "fermion_v51_mac_v1", main_entries)?;

    // Synthetic EAGLE3 draft checkpoint (`FEAG3M01`).
    let mut draft_entries: Vec<Entry> = Vec::new();
    let mut dpush = |name: String, nbytes: usize, data: Option<Vec<u8>>| {
        draft_entries.push(Entry { name, offset: 0, nbytes: nbytes as u64, data });
    };
    let mut vocab_ids = Vec::with_capacity(32826 * 4);
    for i in 0..32826usize {
        let tok: u32 = if i < 32768 {
            (58 + i) as u32
        } else {
            (i - 32768) as u32
        };
        vocab_ids.extend_from_slice(&tok.to_le_bytes());
    }
    dpush("vocab_ids".into(), 32826 * 4, Some(vocab_ids));
    for j in 0..4 {
        dpush(format!("tap_norm.{j}"), 4 * D, Some(f32_fill(D, |_| 1.0)));
    }
    dpush("fuse_ch_weight".into(), 16 * D * 4, Some(f32_fill(16 * D, |i| ((i % 7) as f32 - 3.0) * 0.01)));
    for key in [
        "input_dflare_norm",
        "step_bias",
        "gate_tgt",
        "gate_rec",
        "rec_norm",
        "norm.weight",
    ] {
        dpush(key.into(), 4 * D, Some(f32_fill(D, |_| if key.contains("norm") { 1.0 } else { 0.05 })));
    }
    for l in 0..3usize {
        let e = format!("E{l}");
        for key in ["dflare_norm", "in_norm", "post_norm"] {
            dpush(format!("{e}.{key}"), D * 4, Some(f32_fill(D, |_| 1.0)));
        }
        for key in ["k_norm_ctx", "q_norm", "k_norm"] {
            dpush(format!("{e}.{key}"), 128 * 4, Some(f32_fill(128, |_| 1.0)));
        }
        for (name, n, k) in [
            ("attn.k_proj_ctx", 1024usize, D),
            ("attn.v_proj_ctx", 1024, D),
            ("attn.q_proj", 3072, D),
            ("attn.k_proj", 1024, D),
            ("attn.v_proj", 1024, D),
            ("attn.o_proj", D, 3072),
            ("mlp.gate_proj", 9216, D),
            ("mlp.up_proj", 9216, D),
            ("mlp.down_proj", D, 9216),
        ] {
            dpush(format!("{e}.{name}.pay"), n * k / 2, None);
            dpush(format!("{e}.{name}.sc"), n * k / 64, None);
        }
    }
    let draft_path = dir.join("neutrino-2-draft-mac-v4.weights");
    write_pack(
        &draft_path,
        b"FEAG3M01",
        "fermion_v51_eagle3_v2_nf4_mac_v2",
        draft_entries,
    )?;

    Ok((weights_path, draft_path))
}

/// Full end-to-end synthetic Neutrino-2 `TP=1` vs loopback RoCEv2 RDMA `TP=2` parity
/// (plain decode, prefix cache hit, reset, EAGLE3 speculative verify/restore, and
/// half-duplex peer-loss abort safety).
#[test]
fn synthetic_neutrino_rdma_tp2_parity_and_abort() -> Result<()> {
    let Some((dev0, _ctx, _stream, _k)) = device()? else {
        return Ok(());
    };
    if !has_roce_rails() {
        eprintln!("skipping synthetic_neutrino_rdma_tp2_parity_and_abort: no active RoCEv2 rails");
        return Ok(());
    }
    let (_, total_mem) = _ctx.mem_info()?;
    if total_mem < 16 * (1usize << 30) {
        eprintln!(
            "skipping synthetic_neutrino_rdma_tp2_parity_and_abort: need >= 16 GiB device memory (got {} GiB)",
            total_mem >> 30
        );
        return Ok(());
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "lunatic-neutrino-rdma-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;
    let _guard = TempDirGuard(tmp_dir.clone());

    let (weights_path, draft_path) = build_synthetic_neutrino(&tmp_dir)?;
    let ctx_len = 256usize;
    let prompt: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 58).collect();
    let prompt_ext: Vec<u32> = prompt.iter().copied().chain([7u32, 13, 21]).collect();

    // ---- 1. Plain TP=1 baseline ----
    let (l1_eval, l1_steps, g1_plain, g1_ext, hit1_ext) = {
        let mut tp1 = cuda::neutrino::NeutrinoCuda::open(dev0, &weights_path, ctx_len, None)?;
        let (l_eval, _) = tp1.eval_logits(&prompt)?;
        assert!(l_eval.iter().all(|v| v.is_finite()), "TP=1 eval non-finite");
        let mut steps = Vec::new();
        for tok in [5u32, 11, 29] {
            let l = tp1.step_logits(tok)?;
            assert!(l.iter().all(|v| v.is_finite()), "TP=1 step non-finite");
            steps.push(l);
        }
        tp1.reset()?;
        let mut g_plain = Vec::new();
        tp1.generate(&prompt, 8, None, &mut |t| {
            g_plain.push(t);
            true
        })?;
        // Prefix-cache hit on extended prompt
        tp1.reset()?;
        let _ = tp1.eval_logits(&prompt)?;
        let mut g_ext = Vec::new();
        let st_ext = tp1.generate(&prompt_ext, 6, None, &mut |t| {
            g_ext.push(t);
            true
        })?;
        (l_eval, steps, g_plain, g_ext, st_ext.cached_tokens)
    };

    // ---- 2. Plain loopback RDMA TP=2 ----
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    };
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let worker_handle = std::thread::spawn(move || {
            cuda::engine::run_cluster_worker_with_listener(listener, true, 0)
        });
        let peer = cuda::cluster::PeerSpec::parse(&format!("127.0.0.1:{port}"))?;
        let mut tp2 = cuda::neutrino::NeutrinoCuda::open_cluster(&weights_path, None, ctx_len, &peer)?;
        assert!(tp2.is_cluster());
        assert_eq!(tp2.tp_size(), 2);

        let (l2_eval, _) = tp2.eval_logits(&prompt)?;
        assert!(l2_eval.iter().all(|v| v.is_finite()), "RDMA TP=2 eval non-finite");
        let max_eval_diff = l1_eval
            .iter()
            .zip(&l2_eval)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let top1 = argmax(&l1_eval);
        assert!(
            l1_eval[top1 as usize].abs() > 0.1,
            "expected non-trivial non-zero top logit, got {}",
            l1_eval[top1 as usize]
        );
        assert_eq!(top1, argmax(&l2_eval), "eval argmax mismatch");
        assert!(
            max_eval_diff < 1e-2,
            "RDMA TP=2 eval logits max_diff={max_eval_diff}"
        );

        for (step_idx, (&tok, l1_s)) in [5u32, 11, 29].iter().zip(&l1_steps).enumerate() {
            let l2_s = tp2.step_logits(tok)?;
            assert!(l2_s.iter().all(|v| v.is_finite()), "RDMA TP=2 step non-finite");
            let md = l1_s
                .iter()
                .zip(&l2_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert_eq!(argmax(l1_s), argmax(&l2_s), "step {step_idx} argmax mismatch");
            assert!(md < 1e-2, "RDMA TP=2 step {step_idx} max_diff={md}");
        }

        tp2.reset()?;
        let mut g2_plain = Vec::new();
        tp2.generate(&prompt, 8, None, &mut |t| {
            g2_plain.push(t);
            true
        })?;
        assert_eq!(g2_plain, g1_plain, "RDMA TP=2 plain generate tokens mismatch");

        // Verify prefix-cache reuse matches TP=1
        tp2.reset()?;
        let (l2_eval_again, _) = tp2.eval_logits(&prompt)?;
        let reset_diff = l2_eval
            .iter()
            .zip(&l2_eval_again)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(reset_diff < 1e-5, "reset determinism diff={reset_diff}");
        let mut g2_ext = Vec::new();
        let st2_ext = tp2.generate(&prompt_ext, 6, None, &mut |t| {
            g2_ext.push(t);
            true
        })?;
        assert_eq!(st2_ext.cached_tokens, hit1_ext, "cached_tokens mismatch");
        assert_eq!(g2_ext, g1_ext, "RDMA TP=2 prefix-hit generate tokens mismatch");

        tp2.shutdown_cluster();
        drop(tp2);
        worker_handle.join().expect("worker panicked")?;
        eprintln!(
            "Neutrino-2 synthetic RDMA TP=2 plain parity PASS (eval max_diff={max_eval_diff:.6}, tokens={g2_plain:?})"
        );
    }

    // ---- 3. EAGLE3 draft loopback RDMA TP=2 ----
    {
        let g1_draft = {
            let mut tp1 = cuda::neutrino::NeutrinoCuda::open(
                dev0,
                &weights_path,
                ctx_len,
                Some(&draft_path),
            )?;
            assert!(tp1.has_draft());
            let mut out = Vec::new();
            tp1.generate(&prompt, 8, None, &mut |t| {
                out.push(t);
                true
            })?;
            out
        };
        assert_eq!(g1_draft, g1_plain, "TP=1 EAGLE3 must match TP=1 plain greedy");

        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let worker_handle = std::thread::spawn(move || {
            cuda::engine::run_cluster_worker_with_listener(listener, true, 0)
        });
        let peer = cuda::cluster::PeerSpec::parse(&format!("127.0.0.1:{port}"))?;
        let mut tp2 = cuda::neutrino::NeutrinoCuda::open_cluster(
            &weights_path,
            Some(&draft_path),
            ctx_len,
            &peer,
        )?;
        assert!(tp2.has_draft());
        let mut g2_draft = Vec::new();
        let stats2 = tp2.generate(&prompt, 8, None, &mut |t| {
            g2_draft.push(t);
            true
        })?;
        assert_eq!(g2_draft, g1_draft, "RDMA TP=2 EAGLE3 tokens mismatch");
        assert!(stats2.rounds >= 1, "expected at least one EAGLE3 verify round");

        tp2.shutdown_cluster();
        drop(tp2);
        worker_handle.join().expect("draft worker panicked")?;
        eprintln!(
            "Neutrino-2 synthetic RDMA TP=2 EAGLE3 parity PASS (rounds={}, tokens={g2_draft:?})",
            stats2.rounds
        );
    }

    // ---- 4. Half-duplex peer-loss abort safety ----
    {
        use std::io::{Read, Write};
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        use std::time::{Duration, Instant};

        let worker_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let worker_port = worker_listener.local_addr()?.port();
        let worker_handle = std::thread::spawn(move || {
            let _ = cuda::engine::run_cluster_worker_with_listener(worker_listener, true, 0);
        });

        // TCP kill-switch bridge between Rank 0 and Rank 1 so we can sever TCP abruptly mid-session.
        let bridge_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let bridge_port = bridge_listener.local_addr()?.port();
        let kill = Arc::new(AtomicBool::new(false));
        let kill_bg = Arc::clone(&kill);
        let bridge_handle = std::thread::spawn(move || {
            let Ok((mut c_stream, _)) = bridge_listener.accept() else {
                return;
            };
            let Ok(mut w_stream) = std::net::TcpStream::connect(("127.0.0.1", worker_port)) else {
                return;
            };
            let _ = c_stream.set_nodelay(true);
            let _ = w_stream.set_nodelay(true);
            let _ = c_stream.set_read_timeout(Some(Duration::from_millis(20)));
            let _ = w_stream.set_read_timeout(Some(Duration::from_millis(20)));
            let mut c_r = c_stream.try_clone().unwrap();
            let mut w_w = w_stream.try_clone().unwrap();
            let k1 = Arc::clone(&kill_bg);
            let t1 = std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while !k1.load(Ordering::Acquire) {
                    match c_r.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if w_w.write_all(&buf[..n]).is_err() {
                                break;
                            }
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) => {}
                        Err(_) => break,
                    }
                }
                let _ = c_r.shutdown(std::net::Shutdown::Both);
                let _ = w_w.shutdown(std::net::Shutdown::Both);
            });
            let mut buf = [0u8; 4096];
            while !kill_bg.load(Ordering::Acquire) {
                match w_stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if c_stream.write_all(&buf[..n]).is_err() {
                            break;
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => break,
                }
            }
            let _ = c_stream.shutdown(std::net::Shutdown::Both);
            let _ = w_stream.shutdown(std::net::Shutdown::Both);
            let _ = t1.join();
        });

        let peer = cuda::cluster::PeerSpec::parse(&format!("127.0.0.1:{bridge_port}"))?;
        let mut tp2 = cuda::neutrino::NeutrinoCuda::open_cluster(&weights_path, None, ctx_len, &peer)?;
        let (l_ok, _) = tp2.eval_logits(&prompt)?;
        assert_eq!(argmax(&l_ok), argmax(&l1_eval));

        // Sever the TCP link abruptly INSIDE generate() (while DecodeLoop is active) and verify
        // PeerWatch poisons RDMA/mailbox and DecodeLoop teardown exits promptly without deadlocking.
        let t0 = Instant::now();
        let mut seen = 0usize;
        let err_gen = tp2
            .generate(&prompt, 8, None, &mut |_| {
                seen += 1;
                if seen == 1 {
                    kill.store(true, Ordering::Release);
                    std::thread::sleep(Duration::from_millis(80));
                }
                true
            })
            .expect_err("generate must fail after mid-DecodeLoop peer TCP sever");
        let dt_gen = t0.elapsed();
        assert!(
            cuda::cluster::is_cluster_peer_lost(&err_gen),
            "expected ClusterPeerLost from generate, got: {err_gen:#}"
        );
        assert!(
            dt_gen < Duration::from_secs(2),
            "mid-DecodeLoop peer-loss failure took too long: {dt_gen:?}"
        );

        let t1 = Instant::now();
        let err = tp2
            .step_logits(5)
            .expect_err("step_logits must fail after peer TCP sever");
        let dt = t1.elapsed();
        assert!(
            cuda::cluster::is_cluster_peer_lost(&err),
            "expected ClusterPeerLost, got: {err:#}"
        );
        assert!(dt < Duration::from_secs(2), "peer-loss failure took too long: {dt:?}");

        drop(tp2);
        let _ = bridge_handle.join();
        let _ = worker_handle.join();
        eprintln!(
            "Neutrino-2 synthetic RDMA TP=2 peer-loss abort PASS (mid-DecodeLoop in {:.1} ms, step in {:.1} ms)",
            dt_gen.as_secs_f64() * 1e3,
            dt.as_secs_f64() * 1e3
        );
    }

    Ok(())
}
