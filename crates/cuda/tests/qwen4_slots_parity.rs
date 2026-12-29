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

    let mut batch = open(&g, &sc, &shard2, 1024, 3)?;
    batch.prefill_slot(0, &a)?;
    batch.prefill_slot(1, &b)?;
    batch.reset_seq_slot(1)?;
    assert_eq!(batch.slot_pos(1), 0, "reset returns the slot to position 0");
    let got_d = batch.prefill_slot(1, &d)?;
    assert_eq!(got_d, want_d, "a reset slot prefilled with D must match a fresh single-slot prefill of D");
    assert_eq!((batch.slot_pos(0), batch.slot_pos(2)), (24, 0), "other slots untouched");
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

