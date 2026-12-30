//! Vulkan engine parity against the MLX fixtures and the CPU engine (real checkpoint, `CARAMEL_DIR`).
#![cfg(all(feature = "vulkan", not(target_os = "macos")))]

use anyhow::Result;
use model::caramel::cpu::{self, CaramelRequest};
use model::caramel_vk::CaramelVk;

fn dir() -> std::path::PathBuf {
    std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into()
}

fn fx(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
}

fn gpu_or_skip() -> Option<vk::Gpu> {
    match vk::Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: no Vulkan device ({e})");
            None
        }
    }
}

fn bf16_at(w: &[u8], i: usize) -> f32 { f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16) }

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length {} vs {}", a.len(), b.len());
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n: f32 = b.iter().map(|y| y * y).sum();
    (d / n.max(1e-20)).sqrt()
}

fn ids(engine: &CaramelVk, text: &str) -> Vec<u32> {
    engine.encode(text, "normal").unwrap()
}

fn req(ids: Vec<u32>, max_patches: usize) -> CaramelRequest {
    CaramelRequest { text_ids: ids, voice: 0, seed: 697, steps: 16, best_of: 1, schedule: "cosine125_180".to_string(), max_patches, chunk_frames: 8, deadline: None, cancel: None }
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_prefill_matches_reference() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("prefill.json"))?)?;
    let mut ids: Vec<u32> = meta["voices"]["caramel-2-female"]["text_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    ids.push(101);
    let (lm_h, res_h) = engine.debug_prefill(&ids, 0)?;
    let (_, lm_ref) = model::caramel::fixtures::read_npy(&fx("prefill_0_lm_h.npy"))?;
    let (_, res_ref) = model::caramel::fixtures::read_npy(&fx("prefill_0_res_h.npy"))?;
    let (e1, e2) = (rel_rms(&lm_h, &lm_ref), rel_rms(&res_h, &res_ref));
    eprintln!("gpu prefill: lm_h rel-rms {e1:.2e}, res_h rel-rms {e2:.2e}");
    assert!(e1 < 1e-2 && e2 < 1e-2, "lm_h {e1}, res_h {e2}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_matches_cpu_take() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Hey, um... I'm Caramel.");
    let r = req(text.clone(), 2);
    // Same injected noise on both engines.
    let (noise, takes_cpu) = {
        let mut cpu = cpu::CaramelCpu::load(&dir())?;
        let ref_len = 61;
        let plan = model::caramel::config::plan(text.len(), ref_len, 2, 8192)?;
        let noise = cpu::inject_or_draw_noise(697, 1, plan.cap, None);
        let model = model::caramel::model::CaramelModel::new(std::sync::Arc::new(model::caramel::weights::CaramelWeights::open(&dir())?));
        let takes = cpu::run_takes(&model, &text, 0, &noise, 16, "cosine125_180", 2, None, None)?;
        (noise, takes)
    };
    let takes_gpu = engine.debug_run_takes(&r, 1, &noise)?;
    let (gp, gs) = &takes_gpu[0];
    let cp = &takes_cpu[0].patches;
    assert!(gp.len() >= 2 * 256 && cp.len() >= 2 * 256, "gpu {} cpu {}", gp.len(), cp.len());
    for p in 0..2 {
        let e = rel_rms(&gp[p * 256..(p + 1) * 256], &cp[p * 256..(p + 1) * 256]);
        eprintln!("patch {p}: gpu vs cpu rel-rms {e:.2e}");
        assert!(e < 2e-2, "patch {p}: {e}");
    }
    assert_eq!(gp.len(), cp.len(), "both engines stop at the same patch");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_engine_is_deterministic_across_calls() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Hey there.");
    let r = req(text, 2);
    let a = engine.generate_unmastered(&r)?;
    let b = engine.generate_unmastered(&r)?;
    assert_eq!(a.pcm.len(), b.pcm.len());
    assert!(a.pcm == b.pcm, "two identical requests produced different audio");
    assert!(a.timing.flow_ms > 0.0 && a.timing.lm_ms > 0.0);
    eprintln!("timing {:?}", a.timing);
    Ok(())
}





#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_batched_take0_matches_single_take() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Wait, hold on... you actually got the apartment?");
    // Automatic patch cap (max_patches = 0): the engine sizes noise and caches from the same plan.
    let r1 = req(text.clone(), 0);
    let plan = model::caramel::config::plan(text.len(), 61, 0, 8192)?;
    let noise = cpu::inject_or_draw_noise(697, 2, plan.cap, None);
    let single = engine.debug_run_takes(&r1, 1, &noise)?;
    let r2 = CaramelRequest { best_of: 2, ..req(text.clone(), 0) };
    let batched = engine.debug_run_takes(&r2, 2, &noise)?;
    let n_s = single[0].0.len() / 256;
    let n_b = batched[0].0.len() / 256;
    let common = n_s.min(n_b);
    eprintln!("take0: single {n_s} patches, batched {n_b} patches; take1 {} patches", batched[1].0.len() / 256);
    for p in 0..common.min(6) {
        let ep = rel_rms(&single[0].0[p * 256..(p + 1) * 256], &batched[0].0[p * 256..(p + 1) * 256]);
        eprintln!("  patch {p}: rel {ep:.3e}");
    }
    assert!(n_s >= 2 && n_b >= 2, "both takes should generate at least 2 patches");
    // Patch 0 and 1 must match closely (M=1 GEMV vs M=2 MMA can diverge later at FSQ round()).
    for p in 0..2 {
        let ep = rel_rms(&single[0].0[p * 256..(p + 1) * 256], &batched[0].0[p * 256..(p + 1) * 256]);
        assert!(ep < 1e-2, "patch {p} diverged: {ep}");
    }
    assert!((n_s as i64 - n_b as i64).abs() <= 2, "stop patch {n_s} vs {n_b}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_batched_flow_vel_matches_cpu() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Wait, hold on... you actually got the apartment?");
    let cap = 6 * (text.len() - 1) + 10;
    let mut noise = cpu::inject_or_draw_noise(697, 2, cap, None);
    noise[1] = noise[0].clone(); // identical noise: take 1 must then equal take 0
    for b in [2usize] {
    let r2 = CaramelRequest { best_of: b as usize, ..req(text.clone(), 2) };
    let w = model::caramel::weights::CaramelWeights::open(&dir())?;
    let host = model::caramel::model::CaramelModel::new(std::sync::Arc::new(w));
    let st = host.prefill(&text, 0)?;
    let sched = model::caramel::tables::guidance_schedule(16, "cosine125_180")?;
    let t_embs = host.time_table(16, "cosine125_180")?;
    let cond0 = host.cond_projection(&vec![0.0; 256])?;
    let mu = host.mu(&st.lm_h, &st.res_h)?;
    let mu_zero = vec![0.0; mu.len()];
    let host_dbg = 0; let _ = host_dbg;
    let (vel, x) = engine.debug_run_takes_prep_flow(&r2, b, &noise, 0, sched.zero)?;
    eprintln!("b = {b}");
    {
        let seq = engine.debug_seq_rows(b, sched.zero)?;
        let xp4 = (0..4).map(|t| host.linear1_dbg(&noise[0][t * 64..(t + 1) * 64], 64, "estimator.in_proj.weight", "estimator.in_proj.bias")).collect::<Result<Vec<_>>>()?.concat();
        for (row, name) in [(0usize, "row0"), (11, "row11")] {
            let r = &seq[row * 1024..(row + 11) * 1024];
            let tok = |t: usize| &r[t * 1024..(t + 1) * 1024];
            let mub = if row / 11 < b { &mu[..] } else { &mu_zero[..] };
            eprintln!("  {name}: mu0 {:.3e} mu1 {:.3e} t {:.3e} cond0 {:.3e} xp0 {:.3e}  norm {:?}", rel_rms(tok(0), &mub[..1024]), rel_rms(tok(1), &mub[1024..]), rel_rms(tok(2), &t_embs[sched.zero]), rel_rms(tok(3), &cond0[..1024]), rel_rms(tok(7), &xp4[..1024]), tok(0).iter().map(|v| v * v).sum::<f32>().sqrt());
        }
    }
    let j = sched.zero;
    for (take, name) in (0..b).map(|t| (t, if t == 0 { "take0" } else { "take1" })) {
        let x_in = &noise[take][..256];
        let pos = host.velocity(x_in, &mu, &t_embs[j], &cond0)?;
        let neg = host.velocity(x_in, &mu_zero, &t_embs[j], &cond0)?;
        let gpos: Vec<f32> = (0..256).map(|i| vel[take * 11 * 64 + 7 * 64 + i]).collect();
        let gneg: Vec<f32> = (0..256).map(|i| vel[(b + take) * 11 * 64 + 7 * 64 + i]).collect();
        let (ep, en) = (rel_rms(&gpos, &pos), rel_rms(&gneg, &neg));
        eprintln!("{name}: pos vel rel {ep:.3e}, neg vel rel {en:.3e}");
        assert!(ep < 1e-2 && en < 1e-2, "{name}: pos {ep:.3e} neg {en:.3e}");
    }
    let _ = x;
    }
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_vocoder_matches_reference_and_streams_identically() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let w = model::caramel::weights::CaramelWeights::open(&dir())?;
    let voc = model::caramel_vk::CaramelVocoderGpu::load(&gpu, &w)?;
    let (_, patches) = model::caramel::fixtures::read_npy(&fx("take0_patches.npy"))?;
    let (_, want) = model::caramel::fixtures::read_npy(&fx("take0_wav.npy"))?;
    let t0 = std::time::Instant::now();
    let got = voc.decode(&gpu, &patches, false)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(got.len(), want.len());
    let sig: f64 = want.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let err: f64 = got.iter().zip(&want).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    let snr = 10.0 * (sig / err.max(1e-30)).log10();
    eprintln!("gpu vocoder buffered ({:.2} s audio): {ms:.1} ms, SNR {snr:.1} dB", got.len() as f64 / 48_000.0);
    assert!(snr >= 40.0, "gpu vocoder SNR {snr:.1} dB < 40 dB");
    // Streamed in 2-patch + remaining chunks must match buffered within 1e-4.
    let split = 2 * 4 * 64;
    voc.reset_state(&gpu)?;
    let c1 = voc.decode(&gpu, &patches[..split], true)?;
    let c2 = voc.decode(&gpu, &patches[split..], true)?;
    let joined: Vec<f32> = c1.into_iter().chain(c2).collect();
    let max_d = joined.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("gpu vocoder stream vs buffered max |diff| {max_d:.2e}");
    assert!(max_d < 1e-4, "max diff {max_d}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_stream_matches_generate_unmastered_and_emits_incrementally() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Hey, um... I'm Caramel. This is actually my voice.");
    let base_req = CaramelRequest {
        text_ids: text,
        voice: 0,
        seed: 697,
        steps: 7,
        best_of: 1,
        schedule: "cosine125_180".to_string(),
        max_patches: 0,
        chunk_frames: 8,
        deadline: None,
        cancel: None,
    };
    let buffered = engine.generate_unmastered(&base_req)?;
    assert_eq!(buffered.stop, cpu::CaramelStop::Eos);
    assert!(buffered.patches >= 8, "expected multi-second sentence, got {} patches", buffered.patches);

    for chunk_frames in [4usize, 8usize] {
        let sreq = CaramelRequest { chunk_frames, ..base_req.clone() };
        let mut pcm = Vec::new();
        let mut chunks = 0usize;
        let t0 = std::time::Instant::now();
        let res = engine.stream(&sreq, |wav| {
            chunks += 1;
            pcm.extend_from_slice(wav);
            Ok(true)
        })?;
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(res.stop, cpu::CaramelStop::Eos);
        assert_eq!(res.patches, buffered.patches);
        assert_eq!(pcm.len(), buffered.pcm.len());
        let max_d = pcm.iter().zip(&buffered.pcm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "stream chunk_frames={chunk_frames}: patches={} chunks={chunks} prep={:.1}ms flow={:.1}ms lm={:.1}ms voc={:.1}ms ttfa={:.1}ms total={:.1}ms max|diff|={max_d:.2e}",
            res.patches, res.timing.prep_ms, res.timing.flow_ms, res.timing.lm_ms, res.timing.vocoder_ms, res.timing.ttfa_ms, total_ms
        );
        assert!(max_d < 1e-4, "chunk_frames={chunk_frames} max |diff| {max_d}");
        assert!(chunks > 1, "expected multiple chunks, got {chunks}");
        assert!(
            res.timing.ttfa_ms > 0.0 && res.timing.ttfa_ms < total_ms * 0.5,
            "expected incremental TTFA < 50% of total ({:.1} vs {:.1} ms)",
            res.timing.ttfa_ms,
            total_ms
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_stream_consumer_close_and_cancel_stop_early() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelVk::load(gpu, &dir())?;
    let text = ids(&engine, "Hey, um... I'm Caramel. This is actually my voice.");
    let base_req = CaramelRequest {
        text_ids: text,
        voice: 0,
        seed: 697,
        steps: 7,
        best_of: 1,
        schedule: "cosine125_180".to_string(),
        max_patches: 20,
        chunk_frames: 4,
        deadline: None,
        cancel: None,
    };

    // 1. Consumer early close stops immediately after the first chunk.
    for (chunk_frames, want_patches) in [(4usize, 1usize), (8usize, 2usize)] {
        let mut seen = 0usize;
        let res = engine.stream(&CaramelRequest { chunk_frames, ..base_req.clone() }, |_| {
            seen += 1;
            Ok(false)
        })?;
        assert_eq!(seen, 1);
        assert_eq!(res.stop, cpu::CaramelStop::ConsumerClosed);
        assert_eq!(res.patches, want_patches);
        assert!(res.timing.ttfa_ms > 0.0);
    }

    // 2. Mid-stream cancel inside on_chunk stops on the next iteration without emitting more chunks.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_cb = Arc::clone(&cancel);
    let mut seen = 0usize;
    let res = engine.stream(
        &CaramelRequest { chunk_frames: 8, cancel: Some(cancel), ..base_req.clone() },
        |_| {
            seen += 1;
            cancel_cb.store(true, Ordering::Relaxed);
            Ok(true)
        },
    )?;
    assert_eq!(seen, 1);
    assert_eq!(res.stop, cpu::CaramelStop::Cancelled);
    assert_eq!(res.patches, 2);

    // 3. Pre-start cancel stops before emitting any chunk or running prefill.
    let pre_cancel = Arc::new(AtomicBool::new(true));
    let mut seen = 0usize;
    let res = engine.stream(&CaramelRequest { cancel: Some(pre_cancel), ..base_req.clone() }, |_| {
        seen += 1;
        Ok(true)
    })?;
    assert_eq!(seen, 0);
    assert_eq!(res.stop, cpu::CaramelStop::Cancelled);
    assert_eq!(res.patches, 0);
    assert_eq!(res.timing.ttfa_ms, 0.0);

    // 4. Expired deadline stops before emitting any chunk.
    let mut seen = 0usize;
    let res = engine.stream(&CaramelRequest { deadline: Some(Duration::ZERO), ..base_req.clone() }, |_| {
        seen += 1;
        Ok(true)
    })?;
    assert_eq!(seen, 0);
    assert_eq!(res.stop, cpu::CaramelStop::Deadline);
    assert_eq!(res.patches, 0);
    assert_eq!(res.timing.ttfa_ms, 0.0);

    // 5. Invalid steps with Duration::MAX returns Err instead of panicking on deadline arithmetic.
    assert!(engine
        .stream(&CaramelRequest { steps: 1, deadline: Some(Duration::MAX), ..base_req }, |_| Ok(true))
        .is_err());
    Ok(())
}

