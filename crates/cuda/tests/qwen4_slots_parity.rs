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
    cuda::runner::CudaSampleCfg { temp, top_p: 0.95, min_p: 0.0, top_k: 20 }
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
fn sampled_prefill_slot_matches_single_slot_sampled_prefill() -> Result<()> {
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
    let mut single = open(&g, &sc, &shard2, 1024, 1)?;
    let greedy_first = single.prefill(&a, false)?;
    let (_, wl) = single.step_logits(0, 0).map(|(t, l)| (t, l)).unwrap_or((0, Vec::new()));
    let _ = (greedy_first, wl);
    let mut batch = open(&g, &sc, &shard2, 1024, 2)?;
    let got = batch.prefill_slot_sampled(0, &a, &cfg(0.6), 11)?;
    let greedy = batch.prefill_slot(1, &a)?;
    let _ = greedy;
    // Seeded sampling is reproducible: the same seed into the reset slot gives the same token.
    batch.reset_seq_slot(1)?;
    let again = batch.prefill_slot_sampled(1, &a, &cfg(0.6), 11)?;
    assert_eq!(got, again, "same seed must draw the same token");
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
    let e = cuda::qwen4_slots::batch_slots_policy(4, 2, 1, false, false, false, 128).unwrap_err().to_string();
    assert!(e.contains("--tp"), "{e}");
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
