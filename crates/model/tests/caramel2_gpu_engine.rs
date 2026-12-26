//! Metal engine parity against the MLX fixtures and the CPU engine (Apple Silicon, real checkpoint).

use anyhow::Result;
use model::caramel::cpu::{self, CaramelRequest};
use model::caramel_gpu::CaramelGpu;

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
            eprintln!("skipping: no Metal device ({e})");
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

fn ids(engine: &CaramelGpu, text: &str) -> Vec<u32> {
    engine.encode(text, "normal").unwrap()
}

fn req(ids: Vec<u32>, max_patches: usize) -> CaramelRequest {
    CaramelRequest { text_ids: ids, voice: 0, seed: 697, steps: 16, best_of: 1, schedule: "cosine125_180".to_string(), max_patches, chunk_frames: 8, deadline: None, cancel: None }
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn gpu_prefill_matches_reference() -> Result<()> {
    let Some(gpu) = gpu_or_skip() else { return Ok(()) };
    let mut engine = CaramelGpu::load(gpu, &dir())?;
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
    let mut engine = CaramelGpu::load(gpu, &dir())?;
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
    let mut engine = CaramelGpu::load(gpu, &dir())?;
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




