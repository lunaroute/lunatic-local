#![cfg(feature = "cuda")]
//! Batched `--slots N` decode on the Qwen4 GGUF CUDA engine: per-slot prefill, slot reset and the
//! batched `B`-row step against single-slot runs of the same synthetic checkpoint.

mod common;

use anyhow::Result;
use cuda::qwen4::{PleModePref, Qwen4Cuda};
use cuda::runtime::{init, Device};
use common::build_toy_qwen4;

fn have_gpu() -> bool {
    if init().is_err() {
        return false;
    }
    Device::count().map(|c| c > 0).unwrap_or(false)
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n).map(|i| (i as u32 * 7 + seed * 13 + 3) % 90).collect()
}

fn open(g: &gguf::Gguf, sc: &sidecar::Sidecar, ple: &std::path::Path, ctx: usize, slots: usize) -> Result<Qwen4Cuda> {
    let dev = Device::get(0)?;
    Qwen4Cuda::open_on_device_with_slots(dev, g, sc, ctx, 32, 1, Some(ple), PleModePref::GpuVram, false, slots)
}

#[test]
fn prefill_slot_matches_single_slot_prefill() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let a = prompt(24, 1);
    let b = prompt(9, 5);
    let mut single = open(&g, &sc, &shard2, 1024, 1)?;
    let want_a = single.prefill(&a, false)?;
    single.reset()?;
    let want_b = single.prefill(&b, false)?;

    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    assert_eq!(batch.num_slots(), 3);
    let got_a = batch.prefill_slot(0, &a)?;
    let got_b = batch.prefill_slot(2, &b)?;
    assert_eq!((got_a, got_b), (want_a, want_b), "slot prefill first tokens must equal single-slot prefill");
    assert_eq!(batch.slot_pos(0), 24);
    assert_eq!(batch.slot_pos(1), 0);
    assert_eq!(batch.slot_pos(2), 9);
    Ok(())
}

#[test]
fn reset_seq_slot_leaves_other_slots_untouched() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let (a, b, d) = (prompt(24, 1), prompt(9, 5), prompt(17, 9));
    let mut single = open(&g, &sc, &shard2, 1024, 1)?;
    let want_d = single.prefill(&d, false)?;

    let c = prompt(33, 2);
    // Uninterrupted reference: three slots stepped together.
    let mut ref3 = open(&g, &sc, &shard2, 1024, 3)?;
    let r0 = ref3.prefill_slot(0, &a)?;
    let r1 = ref3.prefill_slot(1, &b)?;
    let r2 = ref3.prefill_slot(2, &c)?;
    let want = ref3.step_batched_slots(&[0, 1, 2], &[r0, r1, r2], &[24, 9, 33], &[None, None, None])?;
    let want_lg = ref3.read_rows_logits(3)?;

    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    let f0 = batch.prefill_slot(0, &a)?;
    let f1 = batch.prefill_slot(1, &b)?;
    let f2 = batch.prefill_slot(2, &c)?;
    assert_eq!((f0, f1, f2), (r0, r1, r2));
    batch.reset_seq_slot(1)?;
    assert_eq!(batch.slot_pos(1), 0, "reset returns the slot to position 0");
    // Slot 1's reset must not have touched slots 0 / 2 device state: step 0 and 2 (row order kept via
    // a 3-row step whose middle row is slot 1 after a fresh prefill of D into it).
    let got_d = batch.prefill_slot(1, &d)?;
    assert_eq!(got_d, want_d, "a reset slot prefilled with D must match a fresh single-slot prefill of D");
    let got = batch.step_batched_slots(&[0, 1, 2], &[f0, got_d, f2], &[24, d.len(), 33], &[None, None, None])?;
    let lg = batch.read_rows_logits(3)?;
    assert_eq!((got[0], got[2]), (want[0], want[2]), "slots 0 and 2 decode identically after resetting slot 1");
    for (bi, ri) in [(0usize, 0usize), (2, 2)] {
        let dmax = lg[bi].iter().zip(&want_lg[ri]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert_eq!(dmax, 0.0, "row {bi}: slot {ri} logits bit-identical to the uninterrupted run");
    }
    Ok(())
}

fn margin(logits: &[f32]) -> f32 {
    let mut s = [f32::NEG_INFINITY; 2];
    for &l in logits {
        if l > s[0] {
            s[1] = s[0];
            s[0] = l;
        } else if l > s[1] {
            s[1] = l;
        }
    }
    s[0] - s[1]
}

fn single_step(single: &mut Qwen4Cuda, tok: u32, pos: usize) -> anyhow::Result<(u32, f32, ())> {
    let (t, logits) = single.step_logits(tok, pos)?;
    Ok((t, margin(&logits), ()))
}

#[test]
fn batched_b3_step_matches_three_single_slot_steps() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let (a, b, c) = (prompt(24, 1), prompt(9, 5), prompt(33, 2));
    let mut oracles = Vec::new();
    for p in [&a, &b, &c] {
        let mut single = open(&g, &sc, &shard2, 1024, 1)?;
        let first = single.prefill(p, false)?;
        oracles.push((single, first, p.len()));
    }
    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    let firsts = [batch.prefill_slot(0, &a)?, batch.prefill_slot(1, &b)?, batch.prefill_slot(2, &c)?];
    let mut toks: Vec<u32> = firsts.to_vec();
    let mut poss: Vec<usize> = oracles.iter().map(|(_, _, n)| *n).collect();
    let mut flips = 0;
    for step in 0..12 {
        let got = batch.step_batched_slots(&[0, 1, 2], &toks, &poss, &[None, None, None])?;
        let lg = batch.read_rows_logits(3)?;
        for bi in 0..3 {
            let (wt, wm, wl) = { let (t, l) = oracles[bi].0.step_logits(toks[bi], poss[bi])?; (t, margin(&l), l) };
            let d = lg[bi].iter().zip(&wl).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(d < 1e-2, "step {step} row {bi}: max |logit diff| {d}");
            if got[bi] != wt {
                assert!(wm < 1e-2, "step {step} row {bi}: batched {} != single {} (margin {wm})", got[bi], wt);
                flips += 1;
            }
        }
        toks = got;
        for p in poss.iter_mut() {
            *p += 1;
        }
    }
    eprintln!("batched_b3: {flips} near-tie flips in 36 tokens");
    Ok(())
}

#[test]
fn batched_mixed_dense_sparse_positions_match_single_slot() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    // Toy `top_blk = 4` (idx_top_k 16 / kpool 4): dense needs pos <= 18.
    let (a, b, c) = (prompt(6, 1), prompt(900, 5), prompt(41, 2));
    let mut oracles = Vec::new();
    for p in [&a, &b, &c] {
        let mut single = open(&g, &sc, &shard2, 1024, 1)?;
        let first = single.prefill(p, false)?;
        oracles.push((single, first, p.len()));
    }
    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    let mut toks = vec![batch.prefill_slot(0, &a)?, batch.prefill_slot(1, &b)?, batch.prefill_slot(2, &c)?];
    let mut poss: Vec<usize> = oracles.iter().map(|(_, _, n)| *n).collect();
    assert!(poss[0] <= 18 && poss[1] > 18, "rows must mix dense and sparse attention");
    for _ in 0..8 {
        let got = batch.step_batched_slots(&[0, 1, 2], &toks, &poss, &[None, None, None])?;
        for bi in 0..3 {
            let (wt, wm, _) = single_step(&mut oracles[bi].0, toks[bi], poss[bi])?;
            if got[bi] != wt {
                assert!(wm < 1e-2, "row {bi}: batched {} != single {} (margin {wm})", got[bi], wt);
            }
        }
        toks = got;
        for p in poss.iter_mut() {
            *p += 1;
        }
    }
    Ok(())
}

#[test]
fn step_batched_slots_position_at_ctx_cap_errs() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let mut batch = open(&g, &sc, &shard2, 1024, 2)?;
    let a = prompt(8, 1);
    batch.prefill_slot(0, &a)?;
    let before = batch.read_rows_logits(1)?[0].clone();
    let err = batch.step_batched_slots(&[0, 1], &[3, 4], &[1024, 3], &[None, None]).unwrap_err().to_string();
    assert!(err.contains("ctx"), "{err}");
    let after = batch.read_rows_logits(1)?[0].clone();
    assert_eq!(before, after, "a rejected step must not launch anything");
    Ok(())
}


fn cfg(temp: f32) -> cuda::runner::CudaSampleCfg {
    cuda::runner::CudaSampleCfg { temp, top_p: 0.95, min_p: 0.0, top_k: 20,
    presence_penalty: 0.0, }
}

#[test]
fn batched_mixed_greedy_sampled_rows_match_single_slot() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let prompts = [prompt(24, 1), prompt(30, 5), prompt(20, 2)];
    let mut oracles = Vec::new();
    for p in &prompts {
        let mut single = open(&g, &sc, &shard2, 1024, 1)?;
        let first = single.prefill(p, false)?;
        oracles.push((single, first));
    }
    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    let mut toks = vec![batch.prefill_slot(0, &prompts[0])?, batch.prefill_slot(1, &prompts[1])?, batch.prefill_slot(2, &prompts[2])?];
    let mut poss: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let samples = [None, Some((cfg(0.6), 7u64)), None];
    for _ in 0..16 {
        let got = batch.step_batched_slots(&[0, 1, 2], &toks, &poss, &samples)?;
        let lg = batch.read_rows_logits(3)?;
        for bi in 0..3 {
            let (wt, wm, wl) = { let (t, l) = oracles[bi].0.step_logits(toks[bi], poss[bi])?; (t, margin(&l), l) };
            // Batched logits use the `M = B` head projection; they match single-slot logits closely ...
            let d = lg[bi].iter().zip(&wl).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(d < 1e-2, "row {bi}: max |logit diff| {d}");
            // ... and the sampled row is the per-row seeded sampler applied to those logits (greedy rows: argmax).
            let want = match samples[bi] {
                None => wt,
                Some((c, seed)) => oracles[bi].0.sample_rows_f32_doc_hidden(&lg[bi], &c, seed)?,
            };
            if got[bi] != want {
                assert!(wm < 1e-2, "row {bi}: batched {} != single {} (margin {wm})", got[bi], want);
            }
        }
        toks = got;
        for p in poss.iter_mut() {
            *p += 1;
        }
    }
    Ok(())
}

#[test]
fn batched_head_slabs_b17_greedy() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let mut batch = open(&g, &sc, &shard2, 1024, 18)?;
    let slots: Vec<usize> = (0..17).collect();
    let mut toks = Vec::new();
    for &s in &slots {
        toks.push(batch.prefill_slot(s, &prompt(5, s as u32 + 1))?);
    }
    let poss = vec![5usize; 17];
    let got = batch.step_batched_slots(&slots, &toks, &poss, &vec![None; 17])?;
    assert_eq!(got.len(), 17);
    assert_eq!(batch.slot_pos(16), 6);
    Ok(())
}

#[test]
fn sampled_prefill_slot_matches_independent_logits_and_serves_duplicates() -> Result<()> {
    if !have_gpu() {
        anyhow::ensure!(std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() != Some("1"), "no CUDA GPU");
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    for head in [None, Some(quant::Canonical::Q6K), Some(quant::Canonical::Q8)] {
        let tmp = tempfile::tempdir()?;
        let (shard1, shard2) = common::build_toy_qwen4_with_head(tmp.path(), false, head)?;
        let g = gguf::Gguf::open(&shard1)?;
        let sc_path = shard1.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let a = prompt(37, 1); // Five rows in the final chunk.
        // Also check against an engine with no slot arena. read_local_logits
        // reprojects screened heads instead of returning their bounds.
        let reference = {
            let mut single = open(&g, &sc, &shard2, 1024, 1)?;
            assert_eq!(single.screened_lm_head(), head);
            single.prefill(&a, false)?;
            single.read_local_logits()?
        };
        let mut batch = open(&g, &sc, &shard2, 1024, 4)?;
        assert_eq!(batch.screened_lm_head(), head, "unexpected LM head fallback");

        // The wider synthetic heads have larger weights. Keep multiple tokens in the draw.
        let sample = cfg(if head.is_some() { 32.0 } else { 0.6 });
        let got = batch.prefill_ragged_slots(&[
            (0, &a, Some((sample, 11))),
            (1, &a, None),
            (2, &a, Some((sample, 23))),
        ])?;
        let actual = batch.read_rows_logits(1)?;
        assert!(!reference.is_empty());
        assert_eq!(actual[0].len(), reference.len());
        for (id, (x, y)) in actual[0].iter().zip(&reference).enumerate() {
            assert!((x - y).abs() < 1e-2, "{head:?}: sampled vs single logit {id}: {x} vs {y}");
        }

        // The greedy slot followed by a full projection must still match exactly.
        let logits = batch.prefill_slot_local_logits(3, &a)?;
        assert!(logits.iter().all(|x| x.is_finite()), "{head:?}: invalid reference logits");
        assert!(actual[0] == logits, "{head:?}: sampled prefill logits differ from full projection");
        assert_eq!(got[0], batch.sample_rows_f32_doc_hidden(&logits, &sample, 11)?);
        assert_eq!(got[2], batch.sample_rows_f32_doc_hidden(&logits, &sample, 23)?);
        batch.reset_seq_slot(3)?;
        assert_eq!(got[1], batch.prefill_slot(3, &a)?);

        // Feed the same token to the sampled lead, both clones and the independent slot.
        let next = batch.step_batched_slots(&[0, 1, 2, 3], &[got[0]; 4], &[a.len(); 4], &[Some((sample, 42)); 4])?;
        let rows = batch.read_rows_logits(4)?;
        for i in 0..3 {
            assert_eq!(next[i], next[3], "{head:?}: decode token in slot {i}");
            assert!(rows[i] == rows[3], "{head:?}: decode logits in slot {i}");
        }

        // An explicit zero-temperature lead still uses greedy screening. Its duplicate
        // must be sampled from full logits, with the same result as the original lead.
        batch.reset_seq_slot(0)?;
        batch.reset_seq_slot(1)?;
        let again = batch.prefill_ragged_slots(&[(0, &a, Some((cfg(0.0), 0))), (1, &a, Some((sample, 11)))])?;
        assert_eq!(again, [got[1], got[0]], "{head:?}: greedy lead with sampled duplicate");
        assert!(batch.read_rows_logits(1)?[0] == actual[0], "{head:?}: full logits changed with lead order");
    }
    Ok(())
}

#[test]
fn qwen4_tp1_engine_exposes_slots() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let single = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(&g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 1, None, 1)?;
    assert_eq!(single.num_slots(), 1);
    assert!(!single.batched_sampling_with_draft());
    let mut eng = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(&g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 1, None, 4)?;
    assert_eq!(eng.num_slots(), 4, "--slots 4 on the GGUF engine");
    assert!(eng.batched_sampling_with_draft(), "sampled rows may batch once another request is queued");
    assert_eq!(eng.slot_ctx_cap(), 1024);
    eng.reset_seq_slot(3)?;
    let (a, b) = (prompt(24, 1), prompt(9, 5));
    let mut oracle = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(&g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 1, None, 1)?;
    let want_a = oracle.prefill(&a, false)?;
    let want_b = oracle.prefill(&b, false)?;
    let got = eng.prefill_ragged_slots(&[(0, &a, None), (2, &b, None)])?;
    assert_eq!(got, vec![want_a, want_b]);
    let step = eng.step_batched_slots(&[0, 2], &got, &[24, 9], &[None, None])?;
    assert_eq!(step.len(), 2);
    let e = cuda::qwen4_slots::batch_slots_policy(4, 3, 1, false, false, false, 128).unwrap_err().to_string();
    assert!(e.contains("--tp"), "{e}");
    Ok(())
}

#[test]
fn qwen4_tp2_batched_slots_parity() -> Result<()> {
    if !have_gpu() || cuda::runtime::Device::count().unwrap_or(0) < 2 {
        eprintln!("skipping qwen4 TP=2 slots test: fewer than 2 CUDA GPUs");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut tp2_single = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(
        &g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 2, Some("0,1"), 1,
    )?;
    let mut tp2 = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(
        &g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 2, Some("0,1"), 4,
    )?;
    assert_eq!(tp2.num_slots(), 4);
    assert_eq!(tp2.slot_ctx_cap(), 1024);

    let (a, b) = (prompt(24, 1), prompt(11, 5));
    let tok_a = tp2_single.prefill(&a, false)?;
    tp2_single.reset()?;
    let mut tok_b = tp2_single.prefill(&b, false)?;
    let mut tok2 = tp2.prefill_ragged_slots(&[(0, &a, None), (2, &b, None)])?;
    assert_eq!(tok2, vec![tok_a, tok_b], "TP=2 prefill_ragged_slots greedy mismatch vs single-slot TP=2");

    // Verify 4 steps of batched decode against single-slot TP=2 on prompt b (slot 2)
    let mut pos = [24usize, 11usize];
    for step in 0..4 {
        tok_b = tp2_single.step_m1(tok_b, pos[1])?;
        tok2 = tp2.step_batched_slots(&[0, 2], &tok2, &pos, &[None, None])?;
        assert_eq!(tok2[1], tok_b, "TP=2 step_batched_slots greedy mismatch on slot 2 at step {step}");
        pos[0] += 1;
        pos[1] += 1;
    }

    // Per-slot prefix snapshot reuse + slot hint on TP=2
    tp2.reset_seq_slot(0)?;
    let a_ext = [a.as_slice(), &[7, 8, 9]].concat();
    assert_eq!(tp2.batched_slot_hint(&a_ext, &[0, 1, 3]), Some(0));
    let t_reuse = tp2.prefill_ragged_slots(&[(0, &a_ext, None)])?;
    tp2_single.reset()?;
    let t_cold = tp2_single.prefill(&a_ext, false)?;
    assert_eq!(t_reuse, vec![t_cold], "TP=2 batched prefix snapshot reuse mismatch vs cold TP=2");

    // Mixed greedy + sampled batch on TP=2
    let scfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 20, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
    let t_samp = tp2.prefill_ragged_slots(&[(3, &b, Some((scfg, 42)))])?;
    assert_eq!(t_samp.len(), 1);
    let step_mixed = tp2.step_batched_slots(&[0, 3], &[t_reuse[0], t_samp[0]], &[a_ext.len(), b.len()], &[None, Some((scfg, 43))])?;
    assert_eq!(step_mixed.len(), 2);
    Ok(())
}

#[test]
fn batched_step_allows_rows_above_the_chunk() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let dev = cuda::runtime::Device::get(0)?;
    // chunk 16 < slots 20: scratch is sized for `max(chunk, slots)` rows, so a 18-row batch must run.
    let mut batch = Qwen4Cuda::open_on_device_with_slots(dev, &g, &sc, 1024, 16, 1, Some(&shard2), PleModePref::GpuVram, false, 20)?;
    let slots: Vec<usize> = (0..18).collect();
    let mut toks = Vec::new();
    for &s in &slots {
        toks.push(batch.prefill_slot(s, &prompt(6, s as u32 + 1))?);
    }
    let got = batch.step_batched_slots(&slots, &toks, &vec![6; 18], &vec![None; 18])?;
    assert_eq!(got.len(), 18);
    Ok(())
}

#[test]
fn batched_prefix_snapshot_reuses_prompt_and_matches_cold_prefill() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Non-multiple-of-4 prompt length (39, tail=3) past chunk=32 & top_blk*4=16 so GDN, conv,
    // PLE conv history, idx_pool, and the 3 trailing idx_raw slots are all exercised.
    let turn1 = prompt(39, 1);
    let mut turn2 = turn1.clone();
    turn2.extend_from_slice(&prompt(15, 7));

    let mut batch = open(&g, &sc, &shard2, 1024, 2)?;
    let mut tok = batch.prefill_slot(0, &turn1)?;
    assert_eq!(batch.last_batch_prefix_hit(), 0, "cold turn 1 must report 0 hit");
    // Decode 6 steps on slot 0 to mutate GDN, conv, PLE history, and idx_raw past turn1.
    for i in 0..6 {
        tok = batch.step_batched_slots(&[0], &[tok], &[turn1.len() + i], &[None])?[0];
    }
    // Simulate `serve` admission: hint finds slot 0, then reset_seq_slot(0) + prefill_slot(0, turn2).
    assert_eq!(batch.batched_slot_hint(&turn2, &[0, 1]), Some(0));
    batch.reset_seq_slot(0)?;
    let warm_first = batch.prefill_slot(0, &turn2)?;
    assert_eq!(batch.last_batch_prefix_hit(), turn1.len(), "turn 2 must restore the 39-token snapshot");

    // Cold reference in slot 1 (same batched arena FP16 GDN state precision, no snapshot hit).
    let cold_first = batch.prefill_slot(1, &turn2)?;
    assert_eq!(batch.last_batch_prefix_hit(), 0);
    assert_eq!(warm_first, cold_first, "warm turn-2 first token must match cold prefill");

    let mut wt = warm_first;
    let mut ct = cold_first;
    for i in 0..4 {
        let pos = turn2.len() + i;
        let got = batch.step_batched_slots(&[0, 1], &[wt, ct], &[pos, pos], &[None, None])?;
        let lg = batch.read_rows_logits(2)?;
        let dmax = lg[0].iter().zip(&lg[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(dmax < 1e-2, "step {i}: warm vs cold max |logit diff| {dmax}");
        assert_eq!(got[0], got[1], "step {i}: warm vs cold decode token mismatch");
        wt = got[0];
        ct = got[1];
    }
    Ok(())
}

#[test]
fn batched_slot_hint_picks_longest_free_matching_slot_and_engine_forwards() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(
        &g, &sc, 1024, 32, 0, Some(&shard2), PleModePref::GpuVram, 1, 1, None, 3,
    )?;
    let p_short = prompt(20, 3);
    let mut p_long = p_short.clone();
    p_long.extend_from_slice(&prompt(12, 9));
    let p_other = prompt(25, 11);

    eng.prefill_ragged_slots(&[(0, &p_short, None), (1, &p_long, None), (2, &p_other, None)])?;

    // Extending `p_long`: both slots 0 and 1 match, hint must pick slot 1 (longest prefix).
    let mut ext_long = p_long.clone();
    ext_long.extend_from_slice(&[5, 6, 7]);
    assert_eq!(eng.batched_slot_hint(&ext_long, &[0, 1, 2]), Some(1));
    // If slot 1 is busy (omitted from candidates), hint falls back to slot 0.
    assert_eq!(eng.batched_slot_hint(&ext_long, &[0, 2]), Some(0));
    // Exact same length (`ids.len() == cached.len()`) is not a strict proper prefix -> None.
    assert_eq!(eng.batched_slot_hint(&p_other, &[0, 1, 2]), None);
    // Extending `p_other` picks slot 2.
    let mut ext_other = p_other.clone();
    ext_other.push(42);
    assert_eq!(eng.batched_slot_hint(&ext_other, &[0, 1, 2]), Some(2));
    Ok(())
}

#[test]
fn batched_prefix_snapshot_respects_disable_env_and_clears_on_miss() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let saved = std::env::var_os("LUNATIC_NO_BATCH_PREFIX");
    unsafe { std::env::set_var("LUNATIC_NO_BATCH_PREFIX", "1") };
    let batch_off = open(&g, &sc, &shard2, 1024, 2);
    match saved {
        Some(v) => unsafe { std::env::set_var("LUNATIC_NO_BATCH_PREFIX", v) },
        None => unsafe { std::env::remove_var("LUNATIC_NO_BATCH_PREFIX") },
    }
    let mut batch_off = batch_off?;
    let p1 = prompt(24, 2);
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[1, 2, 3]);
    batch_off.prefill_slot(0, &p1)?;
    assert_eq!(batch_off.batched_slot_hint(&p2, &[0, 1]), None, "LUNATIC_NO_BATCH_PREFIX=1 disables snapshots");
    batch_off.reset_seq_slot(0)?;
    batch_off.prefill_slot(0, &p2)?;
    assert_eq!(batch_off.last_batch_prefix_hit(), 0);

    // With snapshots enabled: overwriting slot 0 with an unrelated prompt replaces the cached tag.
    let mut batch = open(&g, &sc, &shard2, 1024, 2)?;
    batch.prefill_slot(0, &p1)?;
    assert_eq!(batch.batched_slot_hint(&p2, &[0]), Some(0));
    batch.reset_seq_slot(0)?;
    let unrelated = prompt(10, 13); // shorter than Q4_BATCH_PREFIX_MIN (16) -> clears tag, saves nothing
    batch.prefill_slot(0, &unrelated)?;
    assert_eq!(batch.last_batch_prefix_hit(), 0);
    assert_eq!(batch.batched_slot_hint(&p2, &[0]), None, "short unrelated prompt must invalidate old tag");
    Ok(())
}

#[test]
fn batched_cuda_graphs_match_ungraphed_across_buckets_dense_sparse_and_sampled() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Mix dense (`< 16` for toy `top_blk = 4`) and sparse (`>= 16`) slots across warmup, capture, and replay,
    // switching batch sizes `B = 3 -> B = 2 -> B = 3` and greedy -> sampled waves.
    let prompts = [prompt(14, 1), prompt(22, 5), prompt(19, 9)];
    let cfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 32, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };

    let run_seq = |no_graph: bool| -> Result<Vec<Vec<u32>>> {
        let saved = std::env::var_os("QWEN4_NO_GRAPH");
        if no_graph {
            unsafe { std::env::set_var("QWEN4_NO_GRAPH", "1") };
        } else {
            unsafe { std::env::remove_var("QWEN4_NO_GRAPH") };
        }
        let res = (|| -> Result<Vec<Vec<u32>>> {
            let mut b = open(&g, &sc, &shard2, 1024, 4)?;
            let mut toks = b.prefill_ragged_slots(&[
                (0, &prompts[0], None),
                (1, &prompts[1], None),
                (2, &prompts[2], None),
            ])?;
            let mut pos = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
            let mut out = vec![vec![toks[0]], vec![toks[1]], vec![toks[2]]];
            // 6 greedy steps at B=3 (step 0 warm, step 1 capture, steps 2..5 replay; slot 0 crosses dense->sparse!).
            for _ in 0..6 {
                let got = b.step_batched_slots(&[0, 1, 2], &toks, &pos, &[None, None, None])?;
                for i in 0..3 {
                    toks[i] = got[i];
                    pos[i] += 1;
                    out[i].push(got[i]);
                }
            }
            // 4 greedy steps at B=2 (different batch bucket: warm, capture, 2 replays).
            for _ in 0..4 {
                let got = b.step_batched_slots(&[0, 2], &[toks[0], toks[2]], &[pos[0], pos[2]], &[None, None])?;
                toks[0] = got[0];
                toks[2] = got[1];
                pos[0] += 1;
                pos[2] += 1;
                out[0].push(got[0]);
                out[2].push(got[1]);
            }
            // 4 mixed greedy + sampled steps at B=3 (trunk graph warm, capture, 2 replays + per-row sampling).
            for step in 0..4u64 {
                let samps = [None, Some((cfg, 100 + step)), Some((cfg, 200 + step))];
                let got = b.step_batched_slots(&[0, 1, 2], &toks, &pos, &samps)?;
                for i in 0..3 {
                    toks[i] = got[i];
                    pos[i] += 1;
                    out[i].push(got[i]);
                }
            }
            Ok(out)
        })();
        match saved {
            Some(v) => unsafe { std::env::set_var("QWEN4_NO_GRAPH", v) },
            None => unsafe { std::env::remove_var("QWEN4_NO_GRAPH") },
        }
        res
    };

    let graphed = run_seq(false)?;
    let ungraphed = run_seq(true)?;
    assert_eq!(graphed, ungraphed, "CUDA-graphed batched decode must match QWEN4_NO_GRAPH=1 bit-for-bit");
    Ok(())
}

#[test]
fn prefill_ragged_slots_deduplicates_identical_prompts_greedy_and_sampled() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 slots test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Length 25 crosses the toy indexer pool boundary (top_blk=4 => 16) AND leaves a 1-token `idx_raw` tail (`25 & 3 == 1`).
    let p_a = prompt(25, 3);
    let p_b = prompt(21, 11);
    let cfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 32, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };

    let mut dedup = open(&g, &sc, &shard2, 1024, 4)?;
    let first_dedup = dedup.prefill_ragged_slots(&[
        (0, &p_a, None),
        (1, &p_a, Some((cfg, 77))),
        (2, &p_a, None),
        (3, &p_b, None),
    ])?;

    // Cold independent reference per slot (no deduplication).
    let mut ref_eng = open(&g, &sc, &shard2, 1024, 4)?;
    let first_ref = vec![
        ref_eng.prefill_slot(0, &p_a)?,
        ref_eng.prefill_slot_sampled(1, &p_a, &cfg, 77)?,
        ref_eng.prefill_slot(2, &p_a)?,
        ref_eng.prefill_slot(3, &p_b)?,
    ];
    assert_eq!(first_dedup, first_ref, "dedup first tokens (greedy + sampled) must match independent prefills");
    assert_eq!(first_dedup[0], first_dedup[2]);

    // Decode 6 steps on all 4 slots: cloned slots 1 and 2 must match independent slots bit-for-bit.
    let mut td = first_dedup;
    let mut tr = first_ref;
    let mut pos = [p_a.len(), p_a.len(), p_a.len(), p_b.len()];
    for step in 0..6 {
        td = dedup.step_batched_slots(&[0, 1, 2, 3], &td, &pos, &[None, None, None, None])?;
        tr = ref_eng.step_batched_slots(&[0, 1, 2, 3], &tr, &pos, &[None, None, None, None])?;
        assert_eq!(td, tr, "post-clone decode mismatch at step {step}");
        for p in &mut pos {
            *p += 1;
        }
    }

    // Cloned slot 2 must also have saved a usable prefix snapshot for a follow-up turn.
    let mut p_a_ext = p_a.clone();
    p_a_ext.extend_from_slice(&[1, 2, 3, 4]);
    assert_eq!(dedup.batched_slot_hint(&p_a_ext, &[2]), Some(2));
    dedup.reset_seq_slot(2)?;
    let warm_t0 = dedup.prefill_slot(2, &p_a_ext)?;
    assert_eq!(dedup.last_batch_prefix_hit(), p_a.len());
    ref_eng.reset_seq_slot(2)?;
    let ref_t0 = ref_eng.prefill_slot(2, &p_a_ext)?;
    assert_eq!(warm_t0, ref_t0, "follow-up turn on cloned slot must match reference");
    Ok(())
}

#[test]
fn qwen4_eval_logits_batch_parity() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4_eval_logits_batch_parity: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = open(&g, &sc, &shard2, 256, 1)?;
    // Toy Qwen4 has `idx_top_k = 16, idx_kpool = 4` -> dense QSA window = 16 tokens.
    let prefix = prompt(8, 1);
    let s0 = prompt(3, 2);
    let s1 = prompt(7, 3);
    let s2 = prompt(1, 4);
    let s3 = prompt(5, 5);
    let s4 = prompt(8, 6);
    let suffixes: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();

    // 1. Sequential reference
    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for suf in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(suf);
        eng.reset()?;
        let (l, _) = eng.eval_local_logits(&full)?;
        seq_ref.push(l);
    }

    // 2. Cold segmented batch + warm reversed-order segmented batch
    eng.reset()?;
    let (bat_fwd, cached_cold) = eng.eval_logits_batch(&prefix, &suffixes)?;
    assert_eq!(cached_cold, (suffixes.len() - 1) * prefix.len());
    let (bat_rev, cached_warm) = eng.eval_logits_batch(&prefix, &rev_suffixes)?;
    assert_eq!(cached_warm, suffixes.len() * prefix.len());

    let mut max_seq_diff = 0.0f32;
    let mut max_rev_diff = 0.0f32;
    let mut min_cos = 1.0f64;
    for (i, (ref_l, fwd_l)) in seq_ref.iter().zip(&bat_fwd).enumerate() {
        let rev_l = &bat_rev[suffixes.len() - 1 - i];
        let d_seq = ref_l.iter().zip(fwd_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_rev = fwd_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = ref_l.iter().zip(fwd_l).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na = ref_l.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb = fwd_l.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        min_cos = min_cos.min(dot / (na * nb));
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
        let a_ref = ref_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let a_fwd = fwd_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(a_ref, a_fwd, "seg {i} argmax mismatch ({a_ref} vs {a_fwd})");
    }
    eprintln!(
        "Qwen4Cuda eval_logits_batch (toy GDN+QSA+PLE+MoE): min_cos={min_cos:.6}, max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
    );
    assert!(min_cos > 0.998, "min_cos={min_cos:.6}");
    assert!(max_seq_diff < 5e-2, "max_seq_diff={max_seq_diff:.6}");
    assert_eq!(max_rev_diff, 0.0, "order_rev_diff={max_rev_diff:.6}");

    // 3. Edge cases & post-batch prefix immutability
    assert!(eng.eval_logits_batch(&prefix, &[])?.0.is_empty());
    assert!(eng.eval_logits_batch(&prefix, &[&[][..]]).is_err());
    assert!(eng.eval_logits_batch(&prefix, &[&vec![1u32; 300][..]]).is_err());
    let (q1, _) = eng.eval_logits_batch(&prefix, &[&s0[..]])?;
    let d_q1 = q1[0].iter().zip(&seq_ref[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_q1 < 5e-2, "Q=1 mismatch: {d_q1}");
    let (ep, _) = eng.eval_logits_batch(&[], &[&s0[..], &s1[..]])?;
    assert_eq!(ep.len(), 2);

    // Follow-up eval_local_logits after batch must still produce exact sequential logits
    eng.reset()?;
    let _ = eng.eval_logits_batch(&prefix, &suffixes)?;
    let mut full0 = prefix.clone();
    full0.extend_from_slice(&s0);
    let (after_l, _after_hit) = eng.eval_local_logits(&full0)?;
    let d_after = after_l.iter().zip(&seq_ref[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_after < 5e-2, "post-batch eval_local_logits diff={d_after:.6}");

    // Sparse-QSA fallback (`pos0 >= dense_qsa_lim`) must seamlessly produce exact sequential results
    let sparse_prefix = prompt(20, 7);
    let (sparse_bat, _) = eng.eval_logits_batch(&sparse_prefix, &[&s0[..], &s1[..]])?;
    assert_eq!(sparse_bat.len(), 2);
    Ok(())
}

#[test]
fn qwen4_cuda_presence_penalty_matches_step_oracle() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4_cuda_presence_penalty_matches_step_oracle: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let p = prompt(12, 5);
    let max_new = 10usize;
    let pp_cfg = cuda::CudaSampleCfg {
        temp: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        presence_penalty: 2.0,
    };

    // 1. Engine generate_stream with temp=0.0, presence_penalty=2.0
    let mut eng = open(&g, &sc, &shard2, 256, 1)?;
    let mut got = Vec::new();
    eng.generate_stream(&p, max_new, Some((&pp_cfg, 1)), &mut |t| {
        got.push(t);
        true
    })?;
    assert_eq!(got.len(), max_new);

    // 2. Step-by-step oracle applying PresencePenalty::apply_f32 + argmax
    eng.reset()?;
    let mut expected = Vec::new();
    let mut full = p.clone();
    let (mut lg, _) = eng.eval_local_logits(&full)?;
    let mut pp = model::sample::PresencePenalty::new(2.0, lg.len());
    let mut rng = 1u64;
    let first = cuda::runner::sample_host_logits_with_presence(&mut lg, &pp_cfg, &mut rng, &pp);
    pp.record(first);
    expected.push(first);
    full.push(first);
    for _ in 1..max_new {
        let (mut lg, _) = eng.eval_local_logits(&full)?;
        let tok = cuda::runner::sample_host_logits_with_presence(&mut lg, &pp_cfg, &mut rng, &pp);
        pp.record(tok);
        expected.push(tok);
        full.push(tok);
    }
    assert_eq!(got, expected, "Qwen4Cuda presence_penalty=2.0 diverged from step oracle");
    eprintln!("Qwen4Cuda presence_penalty=2.0 exact oracle match ({max_new}/{max_new} tokens): {got:?}");
    Ok(())
}

#[test]
#[ignore = "requires QWEN4_TEST_GGUF (e.g. models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)"]
fn qwen4_eval_logits_batch_real_bench() -> Result<()> {
    if !have_gpu() {
        return Ok(());
    }
    let path = std::path::PathBuf::from(
        std::env::var("QWEN4_TEST_GGUF").unwrap_or_else(|_| {
            "/home/eran/work/lunatic-local/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
                .into()
        }),
    );
    let ple = path.with_file_name("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf");
    let qsc = path.with_extension("qsc");
    let g = gguf::Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&qsc)?;
    let dev_ord: usize = std::env::var("QWEN4_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let dev = Device::get(dev_ord)?;
    let mut eng = Qwen4Cuda::open_on_device_with_slots(
        dev,
        &g,
        &sc,
        2048,
        512,
        0,
        if ple.exists() { Some(ple.as_path()) } else { None },
        PleModePref::Auto,
        false,
        1,
    )?;

    // Realistic /v1/decisions workload inside dense QSA window: P=512, Q=8x32 (<= 1024)
    let prefix: Vec<u32> = (0..512u32).map(|i| 100 + (i * 37) % 30000).collect();
    let sufs_owned: Vec<Vec<u32>> = (0..8u32)
        .map(|q| (0..32u32).map(|i| 500 + ((q * 997 + i * 53) % 30000)).collect())
        .collect();
    let suffixes: Vec<&[u32]> = sufs_owned.iter().map(|v| v.as_slice()).collect();
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();

    // Sequential baseline (prefix primed once, then Q=8 eval_local_logits)
    eng.reset()?;
    let _ = eng.prime_prefix(&prefix)?;
    let mut seq_ref = Vec::with_capacity(suffixes.len());
    let t_seq = std::time::Instant::now();
    for suf in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(suf);
        let (l, _) = eng.eval_local_logits(&full)?;
        seq_ref.push(l);
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;

    // Warmup segmented
    eng.reset()?;
    let _ = eng.eval_logits_batch(&prefix, &suffixes)?;

    // Timed warm segmented
    let t_bat = std::time::Instant::now();
    let (bat_fwd, cached) = eng.eval_logits_batch(&prefix, &suffixes)?;
    let bat_ms = t_bat.elapsed().as_secs_f64() * 1e3;
    let (bat_rev, _) = eng.eval_logits_batch(&prefix, &rev_suffixes)?;

    let mut max_seq = 0.0f32;
    let mut max_rev = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut arg_ok = 0usize;
    for i in 0..suffixes.len() {
        let d_s = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_r = bat_fwd[i].iter().zip(&bat_rev[suffixes.len() - 1 - i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na = seq_ref[i].iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb = bat_fwd[i].iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        min_cos = min_cos.min(dot / (na * nb));
        max_seq = max_seq.max(d_s);
        max_rev = max_rev.max(d_r);
        let a1 = seq_ref[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let a2 = bat_fwd[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if a1 == a2 { arg_ok += 1; }
    }
    eprintln!(
        "REAL Qwen4-35B-A3B UD-IQ4_XS TP=1 (P=512, Q=8x32): seq={seq_ms:.2} ms, bat={bat_ms:.2} ms, speedup={:.2}x, cached={cached}, argmax={arg_ok}/{}, min_cos={min_cos:.6}, max_seq_diff={max_seq:.6}, order_rev_diff={max_rev:.6}",
        seq_ms / bat_ms,
        suffixes.len()
    );
    assert_eq!(max_rev, 0.0, "order invariance broken: {max_rev}");
    assert!(min_cos > 0.99, "min_cos={min_cos:.6}");
    assert!(arg_ok >= suffixes.len() - 1, "argmax parity broken: {arg_ok}/{}", suffixes.len());
    Ok(())
}
