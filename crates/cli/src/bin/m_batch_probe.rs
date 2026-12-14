//! Per-slot M=1 vs M>1 argmax/logit parity probe for InklingGpu (Metal/Vulkan).
//! Feeds the same token at every position, then compares each batched slot's
//! logits against a sequential M=1 reference. Slots must match to ~1e-5.
use anyhow::Result;
use gguf::Gguf;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use std::path::Path;
#[cfg(feature = "vulkan")]
use tokenizer::Tokenizer;

#[cfg(feature = "vulkan")]
fn main() -> Result<()> {
    let model = std::env::args().nth(1).unwrap_or_else(|| "models/Inkling-2-Mini-UD-IQ4_XS.gguf".into());
    let m_arg: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let g = Gguf::open(Path::new(&model))?;
    let cfg = InklingConfig::from_gguf(&g)?;
    let sc_path = Path::new(&model).with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let gpu = vk::Gpu::new()?;
    let ctx = 8192u32;
    let batch_m = m_arg;
    let mut graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, ctx, batch_m)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let prompt = serve::Engine::render_chat_inkling(
        None,
        &[("user".to_string(), "What is 17 * 23? Reply with just the number and a one-sentence check.".to_string())],
    );
    let ids = tok.encode(&prompt)?;
    let pos = ids.len() as u32;

    // Reference: sequential M=1 with the SAME token at every position
    graph.reset_state(&gpu)?;
    let (anchor, _) = graph.prefill(&gpu, &ids, 0, true)?;
    let anchor = anchor.unwrap();
    let mut ref_logits = Vec::new();
    let mut cur = anchor;
    for i in 0..batch_m {
        let (_t, _) = graph.step(&gpu, &g, cur, pos + i as u32)?;
        ref_logits.push(graph.read_softcapped_logits(&gpu)?);
        cur = anchor;
    }

    // Batched M>1 with the same token everywhere
    graph.reset_state(&gpu)?;
    let (anchor2, _) = graph.prefill(&gpu, &ids, 0, true)?;
    let anchor2 = anchor2.unwrap();
    assert_eq!(anchor, anchor2);
    let batch = vec![anchor2; batch_m];
    let (preds, _) = graph.step_batch_m(&gpu, &batch, pos)?;

    for slot in 0..batch_m {
        let bl = graph.read_softcapped_logits_slot(&gpu, slot)?;
        let rl = &ref_logits[slot];
        let mut max_abs = 0.0f32;
        let mut am_r = 0usize;
        let mut am_b = 0usize;
        for i in 0..rl.len() {
            max_abs = max_abs.max((rl[i] - bl[i]).abs());
            if rl[i] > rl[am_r] { am_r = i; }
            if bl[i] > bl[am_b] { am_b = i; }
        }
        println!("slot {slot}: max|dlogit|={max_abs:.6} argmax_ref={am_r} argmax_batch={am_b} equal={} pred={}", am_r == am_b, preds[slot]);
    }
    Ok(())
}

#[cfg(not(feature = "vulkan"))]
fn main() -> Result<()> {
    anyhow::bail!("requires --features vulkan")
}
