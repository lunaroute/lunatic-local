//! Native Vulkan ECAPA-TDNN speaker-embedding engine (`model::speaker_embedding::EcapaVk`)
//! against the CPU engine (`EcapaTdnn`): identical math on the model crate's synthetic tiny
//! checkpoint (no download needed) and, when `VOICE_ID_DIR` names a real
//! `speechbrain/spkrec-ecapa-voxceleb` export, on the real weights plus a latency table. The
//! ignored `ecapa_vk_real_shape_latency` times the engine on a published-shape synthetic
//! checkpoint (`write_real_shape_ecapa_dir`) so a host without the export can still measure it.
#![cfg(feature = "vulkan")]

use anyhow::Result;
use model::speaker_embedding::{fbank::FbankFrontend, write_real_shape_ecapa_dir, write_tiny_ecapa_dir, EcapaTdnn, EcapaVk};
use std::path::PathBuf;
use std::time::Instant;
use vk::Gpu;

const SAMPLE_RATE: usize = 16_000;

fn tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| amp * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / SAMPLE_RATE as f32).sin())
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

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn gpu_or_skip() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: no GPU device ({e:#})");
            None
        }
    }
}

/// fbank frontend vs the GPU fbank (`vi_fbank_db` + `vi_fbank_norm`), then the full network
/// (embedding and the CUDA-mirrored taps) vs the CPU engine.
#[test]
fn ecapa_vk_matches_cpu_on_tiny_checkpoint() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let dir = tempfile::tempdir()?;
    write_tiny_ecapa_dir(dir.path(), None)?;
    let (cpu, cfg) = EcapaTdnn::load(dir.path())?;
    let eng = EcapaVk::load(&gpu, dir.path())?;
    assert_eq!(eng.embedding_dim(), cfg.embedding_dim);
    let fe = FbankFrontend::new(&cfg.fbank)?;

    for (secs, seed) in [(1usize, 1u64), (2, 2), (7, 3)] {
        let pcm = speech_like(secs * SAMPLE_RATE, seed);
        let (c_feats, t) = fe.extract(&pcm)?;
        let (g_feats, gt) = eng.extract_fbank(&gpu, &pcm)?;
        assert_eq!(t, gt);
        let fe_diff = max_abs(&c_feats, &g_feats);
        eprintln!("tiny {secs}s fbank (t={t}): max_abs={fe_diff:.3e}");
        assert!(fe_diff < 2e-3, "tiny {secs}s fbank max_abs {fe_diff:e}");

        let c = cpu.forward_fbank(&c_feats, t)?;
        let g = eng.forward_fbank(&gpu, &g_feats, t)?;
        let m = max_abs(&c, &g);
        let cos = cosine(&c, &g);
        eprintln!("tiny {secs}s (t={t}): max_abs={m:.3e} cosine={cos:.8}");
        assert!(cos > 0.9999, "tiny {secs}s: cosine {cos}");
        assert!(m < 5e-3, "tiny {secs}s: max_abs {m:e}");

        // End to end (`embed_16k`: fbank + network on the GPU) matches `embed_pcm`'s CPU path.
        let c_emb = cpu.embed_16k(&pcm)?;
        let g_emb = eng.embed_16k(&gpu, &pcm)?;
        let ecos = cosine(&c_emb, &g_emb);
        eprintln!("tiny {secs}s embed_16k: cosine={ecos:.8} max_abs={:.3e}", max_abs(&c_emb, &g_emb));
        assert!(ecos > 0.9999, "tiny {secs}s embed_16k cosine {ecos}");
    }

    // Tap-by-tap bisection on the 1 s clip: every stage matches the CPU engine.
    let pcm = speech_like(SAMPLE_RATE, 9);
    let (feats, t) = fe.extract(&pcm)?;
    let ct = cpu.forward_fbank_taps(&feats, t)?;
    let gt = eng.forward_fbank_taps(&gpu, &feats, t)?;
    assert_eq!(ct.len(), gt.len());
    for ((cn, cv), (gn, gv)) in ct.iter().zip(&gt) {
        assert_eq!(cn, gn);
        let d = max_abs(cv, gv);
        eprintln!("tap {cn}: max_abs={d:.3e}");
        assert!(d < 5e-3, "tap {cn}: max_abs {d:e}");
    }
    Ok(())
}

/// Long clips run the 15 s window path (`embed_16k` averages and re-normalizes windows).
#[test]
fn ecapa_vk_long_clip_windows_match_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let dir = tempfile::tempdir()?;
    write_tiny_ecapa_dir(dir.path(), None)?;
    let (cpu, _cfg) = EcapaTdnn::load(dir.path())?;
    let eng = EcapaVk::load(&gpu, dir.path())?;
    let pcm = speech_like(32 * SAMPLE_RATE, 4);
    let c = cpu.embed_16k(&pcm)?;
    let g = eng.embed_16k(&gpu, &pcm)?;
    let cos = cosine(&c, &g);
    eprintln!("tiny 32s windowed: cosine={cos:.8}");
    assert!(cos > 0.9999, "32s windowed cosine {cos}");

    // A 1 s tone still yields a unit-norm embedding, bit-identical on repeated calls (the single
    // submission chain must be race-free: no shared-memory carry may be reused without a barrier).
    let pcm = tone(SAMPLE_RATE, 220.0, 0.3);
    let emb = eng.embed_16k(&gpu, &pcm)?;
    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "l2 norm = {norm}");
    for i in 0..8 {
        assert_eq!(eng.embed_16k(&gpu, &pcm)?, emb, "call {i} differs from the first");
    }
    Ok(())
}

/// Real-checkpoint parity + latency (`VOICE_ID_DIR=/path/to/ecapa-tdnn-voxceleb`).
#[test]
#[ignore = "needs the real checkpoint: VOICE_ID_DIR"]
fn ecapa_vk_matches_cpu_and_latency_on_real_checkpoint() -> Result<()> {
    let Some(dir) = std::env::var_os("VOICE_ID_DIR") else { return Ok(()) };
    let dir = PathBuf::from(dir);
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let (cpu, _cfg) = EcapaTdnn::load(&dir)?;
    let t0 = Instant::now();
    let eng = EcapaVk::load(&gpu, &dir)?;
    eprintln!(
        "EcapaVk ({}) loaded in {:.1} ms, {:.1} MiB",
        gpu.device_name(),
        t0.elapsed().as_secs_f64() * 1e3,
        eng.memory_gib() * 1024.0
    );
    for (secs, seed) in [(1usize, 11u64), (5, 12), (15, 13), (30, 14), (45, 15)] {
        let pcm = speech_like(secs * SAMPLE_RATE, seed);
        let tc = Instant::now();
        let c = cpu.embed_16k(&pcm)?;
        let cpu_ms = tc.elapsed().as_secs_f64() * 1e3;
        let _ = eng.embed_16k(&gpu, &pcm)?;
        let tg = Instant::now();
        let g = eng.embed_16k(&gpu, &pcm)?;
        let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;
        let cos = cosine(&c, &g);
        eprintln!("{secs:>2}s: cpu={cpu_ms:8.1} ms gpu={gpu_ms:7.1} ms cosine={cos:.8}");
        assert!(cos > 0.9999, "{secs}s cosine {cos}");
    }
    let pcm = speech_like(5 * SAMPLE_RATE, 21);
    let (feats, t) = cpu.fbank().extract(&pcm)?;
    let ct = cpu.forward_fbank_taps(&feats, t)?;
    let gt = eng.forward_fbank_taps(&gpu, &feats, t)?;
    for ((cn, cv), (_, gv)) in ct.iter().zip(&gt) {
        eprintln!("tap {cn}: max_abs={:.3e}", max_abs(cv, gv));
    }
    Ok(())
}

/// GPU vs CPU latency on a synthetic checkpoint with the published model's shapes (`~87 MiB`,
/// random weights), so a host without the real export can still time the engine.
#[test]
#[ignore = "writes an ~87 MiB synthetic checkpoint and runs the CPU engine"]
fn ecapa_vk_real_shape_latency() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let dir = tempfile::tempdir()?;
    write_real_shape_ecapa_dir(dir.path(), None)?;
    let (cpu, _cfg) = EcapaTdnn::load(dir.path())?;
    let t0 = Instant::now();
    let eng = EcapaVk::load(&gpu, dir.path())?;
    eprintln!(
        "EcapaVk ({}) loaded in {:.1} ms, {:.1} MiB",
        gpu.device_name(),
        t0.elapsed().as_secs_f64() * 1e3,
        eng.memory_gib() * 1024.0
    );
    for secs in [1usize, 5, 15, 30, 45] {
        let pcm = speech_like(secs * SAMPLE_RATE, 11 + secs as u64);
        let c = cpu.embed_16k(&pcm)?;
        let _ = eng.embed_16k(&gpu, &pcm)?;
        let mut gpu_ms = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            let g = eng.embed_16k(&gpu, &pcm)?;
            gpu_ms = gpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
            let cos = cosine(&c, &g);
            assert!(cos > 0.9999, "{secs}s cosine {cos}");
        }
        let t = Instant::now();
        let _ = cpu.embed_16k(&pcm)?;
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{secs:>2}s: cpu={cpu_ms:8.1} ms gpu={gpu_ms:7.2} ms ({:.0}x RT, {:.0}x cpu)",
            secs as f64 * 1000.0 / gpu_ms,
            cpu_ms / gpu_ms
        );
    }
    Ok(())
}

/// Stage breakdown with the real checkpoint (`VOICE_ID_DIR`): GPU fbank kernel vs the network
/// (GEMM/post ops). Ignored; prints medians of 3 runs.
#[test]
#[ignore = "needs the real checkpoint: VOICE_ID_DIR"]
fn ecapa_vk_stage_profile() -> Result<()> {
    let Some(dir) = std::env::var_os("VOICE_ID_DIR") else { return Ok(()) };
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let eng = EcapaVk::load(&gpu, std::path::Path::new(&dir))?;
    for secs in [1usize, 5, 15, 30] {
        let pcm = speech_like(secs * SAMPLE_RATE, 31 + secs as u64);
        let mut fbank_ms = Vec::new();
        let mut net_ms = Vec::new();
        let mut frames = 0;
        for _ in 0..3 {
            let t = Instant::now();
            let (feats, t_frames) = eng.extract_fbank(&gpu, &pcm)?;
            fbank_ms.push(t.elapsed().as_secs_f64() * 1e3);
            frames = t_frames;
            let t = Instant::now();
            let _ = eng.forward_fbank(&gpu, &feats, t_frames)?;
            net_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        fbank_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        net_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "Arc {secs:>2}s ({frames} frames): fbank={:7.1} ms  net={:7.1} ms  sum={:7.1} ms ({:.0}x RT)",
            fbank_ms[1], net_ms[1], fbank_ms[1] + net_ms[1],
            secs as f64 * 1000.0 / (fbank_ms[1] + net_ms[1])
        );
    }
    Ok(())
}
