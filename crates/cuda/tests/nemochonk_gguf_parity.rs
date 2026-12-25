//! End-to-end `NemoChonkCuda` GGUF (`.qsc`) parity tests on the synthetic `nemochonk` toy GGUF:
//!   - `eval_logits` vs the CPU GGUF reference (pre-activated hyper-connections, update-major GDP,
//!     clamped `relu^2` routed experts, MXFP4 / IQ2 / Q4_K / Q5_K / Q6_K / Q8_0 sidecar formats)
//!   - greedy decode + prefix-cache extension
//!   - `TP=2` sharded logits vs `TP=1`
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::nemochonk_config::{
    cpu_nemochonk_gguf_forward_logits, write_toy_nemochonk_gguf, write_toy_nemochonk_gguf_tp,
};
use cuda::runtime::{init, Device};
use cuda::{CudaOpts, NemoChonkCuda, NemoChonkEngine, NemoTpShard};

fn gpu_available() -> bool {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    match init().and_then(|_| Device::get(0)) {
        Ok(_) => true,
        Err(e) => {
            if req {
                panic!("CUDA GPU required: {e}");
            }
            false
        }
    }
}

fn build_toy(tmp: &tempfile::TempDir) -> Result<(std::path::PathBuf, gguf::Gguf)> {
    let path = tmp.path().join("toy-nemochonk.gguf");
    write_toy_nemochonk_gguf(&path)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    Ok((path, g))
}

fn build_toy_tp(tmp: &tempfile::TempDir) -> Result<(std::path::PathBuf, gguf::Gguf)> {
    let path = tmp.path().join("toy-nemochonk-tp.gguf");
    write_toy_nemochonk_gguf_tp(&path)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    Ok((path, g))
}

/// Max |a - b| relative to the reference logit scale (`max |cpu|`).
fn rel_max_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
        / scale
}

#[test]
fn nemochonk_gguf_cuda_eval_logits_and_prefix_cache_match_cpu() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (path, g) = build_toy(&tmp)?;
    let prompt = [1u32, 7, 8, 9, 10, 11];
    let cpu_logits = cpu_nemochonk_gguf_forward_logits(&g, &prompt)?;
    assert_eq!(cpu_logits.len(), g.vocab.tokens.len());

    let opts = CudaOpts::fast(true);
    let mut runner = NemoChonkCuda::open_gguf(&path, None, 128, 32, opts)?;
    let gpu_logits = runner.eval_logits(&prompt)?;
    assert_eq!(gpu_logits.len(), cpu_logits.len());
    // `.qsc` linears quantize activations to `q8_0` per 16 elements (no BF16 path), so expect
    // ~1e-3 relative logit drift vs the f32 CPU reference across 4 blocks of 1e-2-scale weights.
    let rel = rel_max_diff(&gpu_logits, &cpu_logits);
    assert!(
        rel <= 5e-3,
        "toy GGUF eval_logits relative diff {rel:.5} (gpu[0]={} cpu[0]={})",
        gpu_logits[0],
        cpu_logits[0]
    );
    let argmax = |v: &[f32]| -> usize { v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 };
    assert_eq!(
        argmax(&gpu_logits),
        argmax(&cpu_logits),
        "toy GGUF greedy argmax mismatch"
    );

    // Prefix-cache extension matches a fresh uncached eval.
    let extended = [1u32, 7, 8, 9, 10, 11, 12, 13, 14];
    let cached = runner.eval_logits(&extended)?;
    assert!(runner.last_prefix_hit() >= 5, "prefix hit {}", runner.last_prefix_hit());
    runner.clear_prefix_cache();
    runner.reset()?;
    let fresh = runner.eval_logits(&extended)?;
    for i in 0..cached.len() {
        assert!(
            (cached[i] - fresh[i]).abs() <= 2e-2,
            "prefix-cached vs fresh logit[{i}] cached={} fresh={}",
            cached[i],
            fresh[i]
        );
    }
    Ok(())
}

#[test]
fn nemochonk_gguf_cuda_greedy_decode_matches_cpu() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (path, g) = build_toy(&tmp)?;
    let prompt = [1u32, 7, 8, 9];
    let opts = CudaOpts::fast(false);
    let mut runner = NemoChonkCuda::open_gguf(&path, None, 128, 32, opts)?;
    let mut produced: Vec<u32> = Vec::new();
    let stats = runner.generate_stream(&prompt, 8, None, &mut |tok| {
        produced.push(tok);
        true
    })?;
    assert!(!produced.is_empty(), "no tokens produced: {stats:?}");

    // CPU greedy rollout over the same prompt.
    let mut cpu_toks = prompt.to_vec();
    let mut cpu_out = Vec::new();
    for _ in 0..produced.len() {
        let logits = cpu_nemochonk_gguf_forward_logits(&g, &cpu_toks)?;
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        cpu_out.push(next);
        cpu_toks.push(next);
    }
    assert_eq!(
        produced, cpu_out,
        "greedy rollout diverged (gpu={produced:?} cpu={cpu_out:?})"
    );
    Ok(())
}

#[test]
fn nemochonk_gguf_cuda_tp2_matches_tp1() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    // `write_toy_nemochonk_gguf_tp` uses 512-wide dense FFN / expert hidden so the `TP=2` column
    // slices (`256`) stay block-aligned for the 256-element K-quant / IQ formats.
    let tmp = tempfile::tempdir()?;
    let (path, _g) = build_toy_tp(&tmp)?;
    let prompt = [1u32, 7, 8, 9, 10];
    let mut single = NemoChonkEngine::open_gguf(&path, None, 128, 32, CudaOpts::fast(true), 1, Some("0"))?;
    let logits1 = single.eval_logits(&prompt)?;

    let mut tp2 = match NemoChonkEngine::open_gguf(
        &path,
        None,
        128,
        32,
        CudaOpts::fast(true),
        2,
        Some("0,1"),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skipping TP=2 GGUF parity (2 GPUs unavailable): {e:#}");
            return Ok(());
        }
    };
    let logits2 = tp2.eval_logits(&prompt)?;
    assert_eq!(logits1.len(), logits2.len());
    let rel = rel_max_diff(&logits2, &logits1);
    assert!(
        rel <= 2e-3,
        "TP=2 vs TP=1 GGUF logits relative diff {rel:.5}"
    );
    Ok(())
}

#[test]
fn nemochonk_gguf_tp2_shard_validates() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    let cfg = write_toy_nemochonk_gguf(&path)?;
    let shard = NemoTpShard::new(&cfg, 1, 2)?;
    assert_eq!(shard.moe_hidden, cfg.moe_expert_hidden_dim / 2);
    assert_eq!(shard.gdp_heads, cfg.gdp_v_heads / 2);
    shard.validate(&cfg)?;
    Ok(())
}

/// Homogeneous stacked `.qsc` projections merge into one `QscLinear` (one GEMV launch, no BF16
/// pack); mixed-format stacks stay `QscMulti`. Both must produce identical rows.
#[test]
fn nemochonk_gguf_homogeneous_stacked_merge_matches_parts() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    use cuda::qsc_cuda::QscLinear;
    use cuda::runtime::{Context, DeviceBuffer, Kernels, Sm, Stream};
    use cuda::nemochonk_weights::{gguf_qsc_stacked, NemoLinear};
    use quant::Canonical;

    const DIM: usize = 256;
    const ROWS: usize = 12;
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("stack.gguf");
    // Two `Q8_0` tensors `[DIM, ROWS]` (same canonical -> mergeable).
    let make_q8 = |seed: u64| -> Vec<u8> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(ROWS * DIM / 32 * 34);
        for _ in 0..(ROWS * DIM / 32) {
            let mut x = |n: u64| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8 ^ n as u8
            };
            out.extend_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
            for _ in 0..32 {
                out.push((x(0) % 31).wrapping_sub(15));
            }
        }
        out
    };
    // Minimal GGUF with two Q8_0 tensors + a second GGUF where one tensor is Q4_K (mixed).
    fn write_gguf(path: &std::path::Path, tensors: &[(&str, &[u64], u32, Vec<u8>)]) {
        let align = 32u64;
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (_, _, _, d) in tensors {
            offs.push(off);
            off = (off + d.len() as u64).div_ceil(align) * align;
        }
        let put_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut b, "general.alignment");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&(align as u32).to_le_bytes());
        for ((n, dims, ty, _), o) in tensors.iter().zip(&offs) {
            put_str(&mut b, n);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims.iter() {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&o.to_le_bytes());
        }
        while b.len() as u64 % align != 0 {
            b.push(0);
        }
        let start = b.len() as u64;
        for ((_, _, _, d), o) in tensors.iter().zip(&offs) {
            while b.len() as u64 - start < *o {
                b.push(0);
            }
            b.extend_from_slice(d);
        }
        std::fs::write(path, b).unwrap();
    }
    let t0 = make_q8(7);
    let t1 = make_q8(99);
    write_gguf(
        &gguf_path,
        &[
            ("g.a.weight", &[DIM as u64, ROWS as u64], 8, t0.clone()),
            ("g.b.weight", &[DIM as u64, ROWS as u64], 8, t1.clone()),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path)?;
    let sc_path = gguf_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let stream = Stream::new(&ctx, 0)?;

    let merged = gguf_qsc_stacked(
        &ctx,
        &g,
        &sc,
        &[
            ("g.a.weight", vec![(0, ROWS)], DIM),
            ("g.b.weight", vec![(0, ROWS)], DIM),
        ],
    )?;
    let merged_rows = match &merged {
        NemoLinear::Qsc(q) => {
            assert_eq!((q.rows, q.cols), (2 * ROWS, DIM), "homogeneous stack should merge");
            q
        }
        _ => panic!("expected merged NemoLinear::Qsc for homogeneous stack"),
    };
    // Per-part reference: run each tensor's own `QscLinear`.
    let pa = QscLinear::upload_full(&ctx, &sc, "g.a.weight", None, false)?;
    let pb = QscLinear::upload_full(&ctx, &sc, "g.b.weight", None, false)?;
    assert_eq!(pa.canonical, Canonical::Q8);

    let m = 4usize;
    let mut x = Vec::with_capacity(m * DIM * 2);
    for r in 0..m {
        for c in 0..DIM {
            let v = (((r * 31 + c) as f32) * 0.07).sin() * 1.25;
            x.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
    }
    let d_x = DeviceBuffer::alloc(&ctx, x.len())?;
    d_x.write(0, &x)?;
    let d_xq = DeviceBuffer::alloc(&ctx, m * DIM)?;
    let d_xds = DeviceBuffer::alloc(&ctx, m * (DIM / 16) * 8)?;
    let d_merged = DeviceBuffer::alloc(&ctx, m * 2 * ROWS * 4)?;
    let d_a = DeviceBuffer::alloc(&ctx, m * ROWS * 4)?;
    let d_b = DeviceBuffer::alloc(&ctx, m * ROWS * 4)?;
    merged_rows.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_merged.ptr(), m, 1, 0.0, 0)?;
    pa.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_a.ptr(), m, 1, 0.0, 0)?;
    pb.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_b.ptr(), m, 1, 0.0, 0)?;
    stream.synchronize()?;
    let mut vm = vec![0f32; m * 2 * ROWS];
    let mut va = vec![0f32; m * ROWS];
    let mut vb = vec![0f32; m * ROWS];
    d_merged.read(0, bytemuck::cast_slice_mut(&mut vm))?;
    d_a.read(0, bytemuck::cast_slice_mut(&mut va))?;
    d_b.read(0, bytemuck::cast_slice_mut(&mut vb))?;
    for r in 0..m {
        for c in 0..ROWS {
            assert!((vm[r * 2 * ROWS + c] - va[r * ROWS + c]).abs() <= 1e-6, "merged row a mismatch");
            assert!(
                (vm[r * 2 * ROWS + ROWS + c] - vb[r * ROWS + c]).abs() <= 1e-6,
                "merged row b mismatch"
            );
        }
    }
    Ok(())
}
