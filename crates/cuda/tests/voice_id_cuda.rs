//! Native CUDA ECAPA-TDNN speaker-embedding engine (`cuda::EcapaCuda`) against the CPU engine
//! (`model::speaker_embedding::EcapaTdnn`): identical math on the model crate's synthetic tiny
//! checkpoint (no download needed) and, when `VOICE_ID_DIR` names a real
//! `speechbrain/spkrec-ecapa-voxceleb` export, on the real weights plus a latency table.
#![cfg(feature = "cuda")]

use anyhow::{Context as _, Result};
use cuda::runtime::{has_cuda_gpu, Device};
use cuda::EcapaCuda;
use model::speaker_embedding::{write_tiny_ecapa_dir, EcapaTdnn};
const SAMPLE_RATE: usize = 16_000;
use std::path::PathBuf;
use std::time::Instant;

fn tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            amp * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
        })
        .collect()
}

/// Syllable-modulated harmonic signal with pauses, so every frame path (short and long) runs.
fn speech_like(samples: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let noise = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        let t = i as f32 / SAMPLE_RATE as f32;
        let env = 0.5 * (1.0 + (2.0 * std::f32::consts::PI * 4.0 * t).sin()).powi(2);
        let f0 = 120.0 + 20.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin();
        let src: f32 = (1..=10).map(|k| (2.0 * std::f32::consts::PI * f0 * k as f32 * t).sin() / k as f32).sum();
        let mut x = (src + 0.05 * noise) * env;
        let edge = |i: usize| i < SAMPLE_RATE / 5 || i + SAMPLE_RATE / 3 > samples;
        if edge(i) {
            x = 0.0;
        }
        out.push(0.3 * x);
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

#[test]
fn ecapa_cuda_matches_cpu_on_tiny_checkpoint() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    write_tiny_ecapa_dir(dir.path(), None)?;
    let (cpu, cfg) = EcapaTdnn::load(dir.path())?;
    let dev = Device::get(0)?;
    let gpu = EcapaCuda::load(dir.path(), dev)?;
    assert_eq!(gpu.embedding_dim(), cfg.embedding_dim);
    for (samples, seed) in [(80usize, 0u64), (SAMPLE_RATE, 1), (2 * SAMPLE_RATE, 2), (7 * SAMPLE_RATE, 3)] {
        let pcm = speech_like(samples, seed);
        let (feats, t) = cpu_fbank(&cpu, &pcm)?;
        let c = cpu.forward_fbank(&feats, t)?;
        let g = gpu.forward_fbank(&feats, t)?;
        assert_eq!(c.len(), g.len());
        let max_abs = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let cos = cosine(&c, &g);
        eprintln!("tiny samples={samples} (t={t}): max_abs={max_abs:.3e} cosine={cos:.8}");
        assert!(cos > 0.99999, "tiny samples={samples}: cosine {cos}");
        assert!(max_abs < 1e-3, "tiny samples={samples}: max_abs {max_abs:e}");
    }
    // `t = 0` must fail cleanly with a range error before launching any kernel.
    let err = gpu.forward_fbank(&[], 0).unwrap_err();
    assert!(format!("{err:#}").contains("fbank t=0"), "unexpected t=0 err: {err:#}");
    Ok(())
}

fn cpu_fbank(cpu: &EcapaTdnn, pcm: &[f32]) -> Result<(Vec<f32>, usize)> {
    // `embed_16k` and `forward_fbank` share the frontend; expose it through a tiny probe:
    // the frontend output for a <= 30 s clip is what `embed_16k` feeds `forward_fbank`.
    Ok(frontend(cpu).extract(pcm)?)
}

fn frontend(cpu: &EcapaTdnn) -> &model::speaker_embedding::FbankFrontend {
    cpu.fbank()
}

/// Real-checkpoint parity + latency (`VOICE_ID_DIR=/path/to/ecapa-tdnn-voxceleb`).
#[test]
#[ignore = "needs the real checkpoint: VOICE_ID_DIR"]
fn ecapa_cuda_matches_cpu_and_latency_on_real_checkpoint() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let Some(dir) = std::env::var_os("VOICE_ID_DIR") else { return Ok(()) };
    let dir = PathBuf::from(dir);
    let (cpu, _cfg) = EcapaTdnn::load(&dir)?;
    let dev = Device::get(0)?;
    let t0 = Instant::now();
    let gpu = EcapaCuda::load(&dir, dev)?;
    eprintln!("EcapaCuda loaded in {:.1} ms, {:.1} MiB on device", t0.elapsed().as_secs_f64() * 1e3, gpu.device_bytes() as f64 / 1048576.0);
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let _ = ord;
    for (secs, seed) in [(1usize, 11u64), (5, 12), (15, 13), (30, 14), (45, 15)] {
        let pcm = speech_like(secs * SAMPLE_RATE, seed);
        let tc = Instant::now();
        let c = cpu.embed_16k(&pcm)?;
        let cpu_ms = tc.elapsed().as_secs_f64() * 1e3;
        // warm
        let _ = gpu.embed_16k(&pcm)?;
        let tg = Instant::now();
        let g = gpu.embed_16k(&pcm)?;
        let _ = g;
        let runs = 5;
        let mut best = f64::MAX;
        let mut g = g;
        for _ in 0..runs {
            let tg = Instant::now();
            g = gpu.embed_16k(&pcm)?;
            best = best.min(tg.elapsed().as_secs_f64() * 1e3);
        }
        let max_abs = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let cos = cosine(&c, &g);
        eprintln!(
            "{secs:>2}s clip: cpu {cpu_ms:8.1} ms | gpu {best:6.2} ms ({:.0}x) | max_abs {max_abs:.2e} cosine {cos:.8}",
            cpu_ms / best
        );
        assert!(cos > 0.99999, "{secs}s: cosine {cos}");
        assert!(max_abs < 1e-3, "{secs}s: max_abs {max_abs:e}");
    }
    Ok(())
}

/// `vi_gemm` vs a naive CPU reference at the ECAPA shapes (multiple M / N tiles, K tails).
#[test]
fn vi_gemm_matches_cpu_reference() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    use cuda::params::TtsOpArgs;
    use cuda::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    for (m, n, k) in [(1024usize, 149usize, 1024usize), (3072, 149, 3072), (128, 3001, 9216), (192, 1, 6144), (1024, 1024, 400), (3072, 149, 128), (48, 701, 12)] {
        let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
        let bias: Vec<f32> = (0..m).map(|_| rnd()).collect();
        let up = |v: &[f32]| -> Result<DeviceBuffer> { let d = DeviceBuffer::alloc(&ctx, v.len() * 4)?; d.write(0, bytemuck::cast_slice(v))?; Ok(d) };
        let da = up(&a)?; let db = up(&b)?; let dbias = up(&bias)?;
        let dc = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let mut args = TtsOpArgs { b0: da.ptr(), b1: db.ptr(), b2: dc.ptr(), b3: dbias.ptr(), a0: m as u32, a1: n as u32, a2: k as u32, ..Default::default() };
        unsafe { kernels.launch("vi_gemm", &LaunchConfig::new([(m as u32).div_ceil(128), (n as u32).div_ceil(128), 1], [256, 1, 1], &stream), &mut args)?; }
        stream.synchronize()?;
        let mut got = vec![0f32; m * n];
        dc.read(0, bytemuck::cast_slice_mut(&mut got))?;
        let mut max_err = 0f32;
        for (i, g) in got.iter().enumerate() {
            let (r, c) = (i / n, i % n);
            let want: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum::<f32>() + bias[r];
            max_err = max_err.max((want - g).abs());
        }
        eprintln!("vi_gemm m={m} n={n} k={k}: max_abs_err={max_err:.3e}");
        assert!(max_err < 2e-3 * (k as f32).sqrt(), "vi_gemm {m}x{n}x{k}: {max_err:e}");
    }
    Ok(())
}

/// Non-ignored kernel parity covering `vi_gemm_tf32_{32x32,64x64,128x128}` and `vi_gemv`
/// on unaligned `(M, N, K)` shapes (`K % 4 != 0`, `N % 4 != 0`) with fused `bias + ReLU + BN + Tanh`.
#[test]
fn vi_gemm_tf32_and_gemv_match_cpu_reference() -> Result<()> {
    use cuda::params::TtsOpArgs;
    use cuda::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    if !kernels.has("vi_gemm_tf32_64x64") {
        eprintln!("skipping TF32 test: kernel not in cubin");
        return Ok(());
    }
    let stream = Stream::new(&ctx, 0)?;
    let mut s = 0xD1B5_4A32_D192_ED03u64;
    let mut rnd = || {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    let cases: [(&str, usize, usize, usize, u32, u32, u32); 6] = [
        ("vi_gemm_tf32_32x32", 67, 65, 19, 32, 128, 1),
        ("vi_gemm_tf32_64x64", 131, 130, 35, 64, 128, 3),
        ("vi_gemm_tf32_128x128", 259, 257, 37, 128, 256, 1),
        ("vi_gemm_tf32_128x128", 513, 513, 17, 128, 256, 0),
        ("vi_gemv", 19, 1, 13, 4, 128, 1),
        ("vi_gemv", 192, 1, 64, 4, 128, 3),
    ];
    for (kname, m, n, k, tile, block, flags) in cases {
        let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
        let bias: Vec<f32> = (0..m).map(|_| rnd() * 0.5).collect();
        let bn_s: Vec<f32> = (0..m).map(|_| 0.5 + 0.5 * rnd().abs()).collect();
        let bn_sh: Vec<f32> = (0..m).map(|_| rnd() * 0.25).collect();
        let up = |v: &[f32]| -> Result<DeviceBuffer> {
            let d = DeviceBuffer::alloc(&ctx, v.len() * 4)?;
            d.write(0, bytemuck::cast_slice(v))?;
            Ok(d)
        };
        let da = up(&a)?; let db = up(&b)?; let dbias = up(&bias)?;
        let ds = up(&bn_s)?; let dsh = up(&bn_sh)?;
        let dc = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let mut args = TtsOpArgs {
            b0: da.ptr(), b1: db.ptr(), b2: dc.ptr(), b3: dbias.ptr(),
            b4: ds.ptr(), b5: dsh.ptr(),
            a0: m as u32, a1: n as u32, a2: k as u32, a3: flags,
            ..Default::default()
        };
        let grid = if kname == "vi_gemv" {
            [(m as u32).div_ceil(tile), 1, 1]
        } else {
            [(m as u32).div_ceil(tile), (n as u32).div_ceil(tile), 1]
        };
        unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [block, 1, 1], &stream), &mut args)?; }
        stream.synchronize()?;
        let mut got = vec![0f32; m * n];
        dc.read(0, bytemuck::cast_slice_mut(&mut got))?;
        let mut max_err = 0f32;
        for (i, &g) in got.iter().enumerate() {
            let (r, c) = (i / n, i % n);
            let mut want: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum::<f32>() + bias[r];
            if flags & 1 != 0 { want = want.max(0.0); }
            want = want * bn_s[r] + bn_sh[r];
            if flags & 2 != 0 { want = want.tanh(); }
            max_err = max_err.max((want - g).abs());
        }
        let tol = if kname == "vi_gemv" { 1e-4 } else { 5e-3 * (k as f32).sqrt() };
        eprintln!("{kname} m={m} n={n} k={k} flags={flags}: max_abs_err={max_err:.3e}");
        assert!(max_err < tol, "{kname} {m}x{n}x{k}: max_err={max_err:e} >= {tol:e}");
    }
    Ok(())
}

/// Layer-by-layer parity on the real checkpoint (`VOICE_ID_DIR`).
#[test]
#[ignore = "needs the real checkpoint: VOICE_ID_DIR"]
fn ecapa_cuda_tap_parity_on_real_checkpoint() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let Some(dir) = std::env::var_os("VOICE_ID_DIR") else { return Ok(()) };
    let dir = PathBuf::from(dir);
    let (cpu, _cfg) = EcapaTdnn::load(&dir)?;
    let gpu = EcapaCuda::load(&dir, Device::get(0)?)?;
    let pcm = speech_like(1 * SAMPLE_RATE, 11);
    let (feats, t) = cpu.fbank().extract(&pcm)?;
    let c = cpu.forward_fbank_taps(&feats, t)?;
    let g = gpu.forward_fbank_taps(&feats, t)?;
    assert_eq!(c.len(), g.len());
    for ((cn, cv), (gn, gv)) in c.iter().zip(&g) {
        assert_eq!(cn, gn);
        let max_abs = cv.iter().zip(gv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = cv.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
        let cos = cosine(cv, gv);
        eprintln!("{cn:<14} len={:<7} max_abs={max_abs:.3e} (|x|max {scale:.3e}) cosine={cos:.8}", cv.len());
    }
    Ok(())
}

#[test]
#[ignore = "needs the real checkpoint: VOICE_ID_DIR"]
fn ecapa_fbank_and_gpu_stage_timing() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let Some(dir) = std::env::var_os("VOICE_ID_DIR") else { return Ok(()) };
    let dir = PathBuf::from(dir);
    let (cpu, _cfg) = EcapaTdnn::load(&dir)?;
    let gpu = EcapaCuda::load(&dir, Device::get(0)?)?;
    for secs in [5usize, 30] {
        let pcm = speech_like(secs * SAMPLE_RATE, 21);
        let t0 = Instant::now();
        let (feats, t) = cpu.fbank().extract(&pcm)?;
        let fb = t0.elapsed().as_secs_f64() * 1e3;
        let _ = gpu.forward_fbank(&feats, t)?;
        let t1 = Instant::now();
        let g = gpu.forward_fbank(&feats, t)?;
        let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
        let _ = g;
        let t2 = Instant::now();
        let e = gpu.embed_16k(&pcm)?;
        let tot = t2.elapsed().as_secs_f64() * 1e3;
        let _ = e;
        eprintln!("{secs:>2}s: fbank(cpu) {fb:.1} ms | forward_fbank(gpu, wall) {gpu_ms:.2} ms | embed_16k total {tot:.1} ms (t={t})");
    }
    Ok(())
}

/// GPU SpeechBrain fbank vs the CPU frontend (validated to 3e-5 against SpeechBrain upstream).
#[test]
fn ecapa_cuda_fbank_matches_cpu_frontend() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    write_tiny_ecapa_dir(dir.path(), None)?;
    let (cpu, cfg) = EcapaTdnn::load(dir.path())?;
    let gpu = EcapaCuda::load(dir.path(), Device::get(0)?)?;
    let fe = cpu.fbank();
    let _ = fe.config();
    assert_eq!(cfg.n_mels, 80);
    for (secs, seed) in [(1usize, 5u64), (9, 6)] {
        let pcm = speech_like(secs * SAMPLE_RATE, seed);
        let (c, tc) = cpu.fbank().extract(&pcm)?;
        let (g, tg) = gpu.extract_fbank(&pcm)?;
        assert_eq!((c.len(), tc), (g.len(), tg));
        let max_abs = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("fbank {secs}s (t={tc}): max_abs={max_abs:.3e}");
        assert!(max_abs < 2e-3, "fbank {secs}s: max_abs {max_abs:e}");
    }
    Ok(())
}

/// Concurrent multi-thread safety on one shared `Arc<EcapaCuda>` (mirrors `voice_http.rs`).
#[test]
fn ecapa_cuda_concurrent_threads_match_serial() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    write_tiny_ecapa_dir(dir.path(), None)?;
    let gpu = std::sync::Arc::new(EcapaCuda::load(dir.path(), Device::get(0)?)?);
    let clips: Vec<Vec<f32>> = [(1usize, 101u64), (2, 202), (3, 303), (4, 404)]
        .into_iter()
        .map(|(s, seed)| speech_like(s * SAMPLE_RATE, seed))
        .collect();
    let serial: Vec<Vec<f32>> = clips
        .iter()
        .map(|p| gpu.embed_16k(p))
        .collect::<Result<_>>()?;
    let handles: Vec<_> = clips
        .into_iter()
        .zip(serial.into_iter())
        .map(|(pcm, want)| {
            let g = std::sync::Arc::clone(&gpu);
            std::thread::spawn(move || -> Result<()> {
                for _ in 0..4 {
                    let got = g.embed_16k(&pcm)?;
                    let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(max_abs < 1e-6, "concurrent embed diverged: max_abs={max_abs:e}");
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker thread panicked")?;
    }
    Ok(())
}
