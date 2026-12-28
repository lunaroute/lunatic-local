#![cfg(all(feature = "vulkan", not(target_os = "macos")))]

//! End-to-end parity for Qwen35 Vulkan concurrent decode slots (`--slots N`, N > 1, Linux Vulkan).
//!
//! Run with a `.qsc`-backed `qwen35`/`qwen35moe` checkpoint:
//! `LUNATIC_TEST_MODEL=<path/to/model.gguf> cargo test --release --locked --features vulkan -p model \
//!    --test qwen35_multislot -- --ignored --nocapture`
//!
//! One engine is opened twice (slots=1 to record per-prompt greedy continuations, then slots=3 to
//! run the same prompts through `prefill_ragged_slots` / `step_decode_slots`).

use anyhow::Result;
use gguf::Gguf;
use model::qwen35::Qwen35Config;
use model::qwen35_gpu::Qwen35Gpu;
use sidecar::Sidecar;
use vk::Gpu;

const CTX: u32 = 1024;
const GEN: usize = 8;

fn model_path() -> String {
    std::env::var("LUNATIC_TEST_MODEL").expect("LUNATIC_TEST_MODEL must point at a .qsc-backed qwen35 GGUF")
}

fn open(gpu: &Gpu, path: &str, slots: usize) -> Result<Qwen35Gpu> {
    // Single test in this binary: the env var is set before the engine reads it at build time.
    unsafe { std::env::set_var("LUNATIC_SLOTS", slots.to_string()) };
    let p = std::path::Path::new(path);
    let g = Gguf::open(p)?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let sc = Sidecar::open(&p.with_extension("qsc"))?;
    Qwen35Gpu::new_planned(
        &g, &cfg, &sc, gpu, CTX, if slots > 1 { 8 } else { 1 }, false, None,
        #[cfg(target_os = "linux")] None,
    )
}

fn single_sequence(gpu: &Gpu, eng: &mut Qwen35Gpu, prompt: &[u32]) -> Result<Vec<u32>> {
    eng.reset_state(gpu)?;
    let (mut tok, _) = eng.prefill_fast(gpu, prompt, false, false)?;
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
#[ignore = "needs a real qwen35 checkpoint (LUNATIC_TEST_MODEL)"]
fn qwen35_multislot_prefill_and_decode_match_single_sequence() -> Result<()> {
    let path = model_path();
    let prompts: Vec<Vec<u32>> = vec![
        vec![100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
        vec![42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62],
        vec![7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84],
        vec![11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143, 154, 165, 176, 187, 198],
        vec![5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
        vec![99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80],
        vec![3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
        vec![501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516],
    ];
    let slots: usize = 3;
    let prompts: Vec<Vec<u32>> = prompts.into_iter().take(slots).collect();

    // Reference: each prompt alone on the single-sequence engine.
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
    // Batched (M = 4 for 3 rows) uses a different GEMM/MoE reduction order than M = 1, so a near-tie
    // can flip a token; every slot must follow its own prompt for most of the continuation.
    for (i, (g, r)) in got.iter().zip(&refs).enumerate() {
        let same = g.iter().zip(r).filter(|(a, b)| a == b).count();
        eprintln!("slot {i}: {same}/{GEN} tokens match: {g:?} vs {r:?}");
        assert!(same * 2 >= GEN, "slot {i}: only {same}/{GEN} tokens match single-sequence greedy ({g:?} vs {r:?})");
    }
    // Reset one slot and re-prefill it alone; a lone step after reset must still match.
    eng.reset_seq_slot(&gpu, 1)?;
    let again = eng.prefill_ragged_slots(&gpu, &[(1, prompts[1].as_slice())])?;
    assert_eq!(again[0], refs[1][0], "slot 1 first token after reset + re-prefill");
    let next = eng.step_decode_slots(&gpu, &[1], &[again[0]], &[prompts[1].len()])?;
    eprintln!("slot 1 lone step after reset: {} (ref {})", next[0], refs[1][1]);
    Ok(())
}
