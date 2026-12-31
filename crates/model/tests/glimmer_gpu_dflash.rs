//! Muse Glimmer 1.5 text generation with the DFlash-2 drafter on Vulkan (`GlimmerGpu` +
//! `Qwen4DFlash2Gpu`) against plain greedy decode, on the real checkpoint.
//!
//! Needs `GLIMMER_GGUF` and either `GLIMMER_DRAFT` or a sibling `dflash-*.gguf` (auto-discovered,
//! same rule as `serve`). Verified on Intel Arc B390 (`qwen4_mm` Xe XMX F16 verify): a counting
//! prompt matches plain greedy token-for-token and seeded T > 0 with the drafter is deterministic.
#![cfg(all(feature = "vulkan", not(target_os = "macos")))]

use anyhow::Result;
use gguf::Gguf;
use model::glimmer_gpu::GlimmerGpu;
use model::glimmer_vk::GlimmerConfig;
use model::qwen4_dflash2_gpu::{discover_qwen4_dflash2, Qwen4DFlash2Gpu};
use model::sample::SampleCfg;
use sidecar::Sidecar;
use vk::Gpu;

#[test]
#[ignore = "needs GLIMMER_GGUF and a DFlash-2 drafter (GLIMMER_DRAFT or sibling dflash-*.gguf)"]
fn glimmer_vk_dflash2_matches_plain_greedy() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let model_path: std::path::PathBuf = std::env::var_os("GLIMMER_GGUF").expect("GLIMMER_GGUF").into();
    let g = Gguf::open(&model_path)?;
    let sc_path = model_path.with_extension("qsc");
    let sc = match Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g) => s,
        _ => {
            sidecar::build(&g, &sc_path, 4096)?;
            Sidecar::open(&sc_path)?
        }
    };
    let cfg = GlimmerConfig::from_gguf(&g)?;
    let draft_env = std::env::var_os("GLIMMER_DRAFT").map(std::path::PathBuf::from);
    let draft_path = discover_qwen4_dflash2(&model_path, draft_env.as_deref())
        .expect("no DFlash-2 drafter: set GLIMMER_DRAFT or place a sibling dflash-*.gguf");
    // Token ids straight from the GGUF vocab (no tokenizer needed), like the Metal parity test.
    let tok_id = |s: &str| -> u32 {
        g.vocab
            .tokens
            .iter()
            .position(|t| t == s)
            .or_else(|| g.vocab.tokens.iter().position(|t| t.trim_start_matches('Ġ') == s))
            .unwrap_or_else(|| panic!("missing vocab token {s:?}")) as u32
    };
    let prompt: Vec<u32> = ["Count", "from", "1", "to", "100", ":", "1", ",", "2", ",", "3", ",", "4", ","]
        .into_iter()
        .map(tok_id)
        .collect();

    let mut plain = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 512)?;
    let plain_out = plain.generate_stream(&g, &sc, &gpu, None, &prompt, 32, None, None, &[], |_| true)?;
    assert_eq!(plain_out.len(), 32);
    // One 15.7 GiB trunk at a time on a 23 GiB heap.
    drop(plain);

    let mut df = Qwen4DFlash2Gpu::open(&draft_path, &g, &sc, &gpu, 64)?;
    let mut drafted = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 512)?;
    let draft_out = drafted.generate_stream(&g, &sc, &gpu, Some(&mut df), &prompt, 32, None, None, &[], |_| true)?;
    assert_eq!(draft_out.len(), 32);
    drop(drafted);
    // Tree verification runs the target at M = 8 on the Xe `qwen4_mm` path, which can flip a
    // near-tie argmax vs the plain M = 1 loop (the sm_86 caveat); a counting prompt has none.
    assert_eq!(draft_out, plain_out, "DFlash-2 greedy must match plain greedy on the counting prompt");

    // Seeded T > 0 with the drafter is deterministic and produces a full-length reply.
    let scfg = SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.01, presence_penalty: 0.0 };
    let mut out_a = Vec::new();
    let run = |df: &mut Qwen4DFlash2Gpu, out: &mut Vec<u32>| -> Result<()> {
        let mut eng = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 512)?;
        eng.generate_stream(&g, &sc, &gpu, Some(df), &prompt, 24, Some((&scfg, 12345)), None, &[], |t| {
            out.push(t);
            true
        })?;
        Ok(())
    };
    run(&mut df, &mut out_a)?;
    let mut out_b = Vec::new();
    run(&mut df, &mut out_b)?;
    assert_eq!(out_a, out_b, "seeded T = 0.6 DFlash-2 must be deterministic");
    assert_eq!(out_a.len(), 24);
    Ok(())
}
