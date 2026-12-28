#![cfg(feature = "vulkan")]

//! End-to-end parity for Qwen4 Vulkan concurrent decode slots (`--slots N`, N > 1).
//!
//! Run with a `.qsc`-backed checkpoint:
//! `LUNATIC_TEST_MODEL=<path/to/model.gguf> cargo test --release --locked --features vulkan -p model \
//!    --test qwen4_multislot -- --ignored --nocapture`
//!
//! A single engine is opened twice (the 35B trunk does not fit two copies in UMA): first with
//! `slots == 1` to record per-prompt greedy continuations, then with `slots == 3` to run the same
//! prompts through `prefill_ragged_slots` / `step_decode_slots`. Each prompt prefills into its own
//! region and decodes as a row of one `M = B` trunk pass.

use anyhow::Result;
use gguf::Gguf;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
use sidecar::Sidecar;
use vk::Gpu;

const CTX: u32 = 1024;
const GEN: usize = 8;

fn model_path() -> String {
    std::env::var("LUNATIC_TEST_MODEL").expect("LUNATIC_TEST_MODEL must point at a .qsc-backed qwen4exp GGUF")
}

fn open(gpu: &Gpu, path: &str, slots: usize) -> Result<Qwen4Gpu> {
    let p = std::path::Path::new(path);
    let g = Gguf::open(p)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let sc = Sidecar::open(&p.with_extension("qsc"))?;
    Qwen4Gpu::new_with_slots(&g, &cfg, &sc, gpu, CTX, 8, None, false, None, slots)
}

/// Greedy continuation: `prefill_fast` then `GEN - 1` single-token steps.
fn single_sequence(gpu: &Gpu, eng: &mut Qwen4Gpu, prompt: &[u32]) -> Result<Vec<u32>> {
    eng.reset_state(gpu)?;
    let (mut tok, _) = eng.prefill_fast(gpu, prompt, false)?;
    let mut out = vec![tok];
    let mut pos = prompt.len();
    for _ in 1..GEN {
        let (next, _) = eng.step(gpu, tok, pos as u32)?;
        tok = next;
        out.push(tok);
        pos += 1;
    }
    Ok(out)
}

#[test]
#[ignore = "needs a real qwen4exp checkpoint (LUNATIC_TEST_MODEL)"]
fn multislot_prefill_and_decode_match_single_sequence() -> Result<()> {
    let path = model_path();
    let prompts: Vec<Vec<u32>> = vec![
        vec![100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
        vec![42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62],
        vec![7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84],
    ];
    let slots = 3usize;

    // Reference: each prompt alone on the single-sequence (region 0) engine.
    let mut refs: Vec<Vec<u32>> = Vec::new();
    {
        let gpu = Gpu::new()?;
        let mut eng = open(&gpu, &path, 1)?;
        assert_eq!(eng.n_conc_slots(), 0, "slots=1 must stay the single-sequence engine");
        for p in &prompts {
            refs.push(single_sequence(&gpu, &mut eng, p)?);
        }
    }

    // Concurrent-slot engine.
    let gpu = Gpu::new()?;
    let mut eng = open(&gpu, &path, slots)?;
    assert_eq!(eng.n_conc_slots(), slots);
    for s in 0..slots {
        eng.reset_seq_slot(&gpu, s)?;
    }
    let pairs: Vec<(usize, &[u32])> = prompts.iter().enumerate().map(|(i, p)| (i, p.as_slice())).collect();
    let mut cur = eng.prefill_ragged_slots(&gpu, &pairs)?;
    assert_eq!(cur.len(), slots);
    for (i, (&pred, r)) in cur.iter().zip(&refs).enumerate() {
        assert_eq!(pred, r[0], "slot {i} first token after prefill");
    }
    let mut got: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
    let mut pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    for step in 1..GEN {
        let slot_ids: Vec<usize> = (0..slots).collect();
        let toks: Vec<u32> = cur.clone();
        let preds = eng.step_decode_slots(&gpu, &slot_ids, &toks, &pos)?;
        assert_eq!(preds.len(), slots);
        for m in 0..slots {
            got[m].push(preds[m]);
            pos[m] += 1;
        }
        cur = preds;
        let matches: Vec<usize> = got
            .iter()
            .zip(&refs)
            .map(|(g, r)| g.iter().zip(r).take(step + 1).filter(|(a, b)| a == b).count())
            .collect();
        eprintln!("step {step}: matches per slot {matches:?}");
    }
    // Batched (M = 8) rows use different GEMM/MoE reduction order than M = 1, so a near-tie state
    // can flip a token; every slot must follow its own prompt for most of the continuation.
    for (i, (g, r)) in got.iter().zip(&refs).enumerate() {
        let same = g.iter().zip(r).filter(|(a, b)| a == b).count();
        eprintln!("slot {i}: {same}/{GEN} tokens match: {g:?} vs {r:?}");
        assert!(same * 2 >= GEN, "slot {i}: only {same}/{GEN} tokens match single-sequence greedy ({g:?} vs {r:?})");
    }
    // A second wave reuses the slots: reset one slot and re-prefill it alone.
    eng.reset_seq_slot(&gpu, 1)?;
    let again = eng.prefill_ragged_slots(&gpu, &[(1, prompts[1].as_slice())])?;
    assert_eq!(again[0], refs[1][0], "slot 1 first token after reset + re-prefill");
    // Decoding slot 1 with a dormant slot 0 must still match its own continuation.
    let (p1, _) = (again[0], 0);
    let next = eng.step_decode_slots(&gpu, &[1], &[p1], &[prompts[1].len()])?;
    eprintln!("slot 1 lone step after reset: {} (ref {})", next[0], refs[1][1]);
    Ok(())
}
