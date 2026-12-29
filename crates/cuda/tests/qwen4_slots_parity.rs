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
