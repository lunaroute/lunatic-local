#![cfg(feature = "cuda")]
//! Best-first DFlash-2 tree verification on the Qwen4 GGUF CUDA engine (dense attention range):
//! hand-built trees verified against sequential single-slot decodes.

mod common;

use anyhow::Result;
use common::build_toy_qwen4;
use cuda::qwen4::{PleModePref, Qwen4Cuda, TreeFrame};
use cuda::runtime::init;
use cuda::runtime::Device;

fn have_gpu() -> bool {
    init().is_ok() && Device::count().map(|c| c > 0).unwrap_or(false)
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n).map(|i| (i as u32 * 7 + seed * 13 + 3) % 90).collect()
}

fn open(g: &gguf::Gguf, sc: &sidecar::Sidecar, ple: &std::path::Path, ctx: usize) -> Result<Qwen4Cuda> {
    let dev = Device::get(0)?;
    Qwen4Cuda::open_on_device_with_slots(dev, g, sc, ctx, 32, 1, Some(ple), PleModePref::GpuVram, false, 1)
}

fn chain_tree(tokens: &[u32]) -> TreeFrame {
    // anchor + tokens; linear parents; depth = index; mask = self + all ancestors.
    let mut t = TreeFrame::new(tokens);
    for i in 0..t.len() {
        t.parent[i] = i as i32 - 1;
        t.depth[i] = i as u32;
        t.anc_mask[i] = if i == 0 { 1 } else { (1u32 << i) | t.anc_mask[i - 1] };
    }
    t
}

/// Sequential reference: decode `n` tokens greedily from `pos0` on a fresh engine with the same
/// prefix; returns the per-step argmax tokens (what the anchor's successors should be).
fn sequential(g: &gguf::Gguf, sc: &sidecar::Sidecar, ple: &std::path::Path, prefix: &[u32], n: usize) -> Result<Vec<u32>> {
    let mut e = open(g, sc, ple, 1024)?;
    let first = e.prefill(prefix, false)?;
    let mut out = vec![first];
    let mut tok = first;
    for i in 0..n - 1 {
        tok = e.step_m1(tok, prefix.len() + i)?;
        out.push(tok);
    }
    Ok(out)
}

#[test]
fn chain_tree_verify_matches_sequential_tokens() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 tree test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let prefix = prompt(1, 1);
    // Anchor = greedy first token; a 15-node chain of the engine's own greedy stream.
    let want = sequential(&g, &sc, &shard2, &prefix, 16)?;
    let tree = chain_tree(&want[..15]);
    let mut e = open(&g, &sc, &shard2, 1024)?;
    let anchor_pred = e.prefill(&prefix, false)?;
    assert_eq!(anchor_pred, want[0]);
    let preds = e.verify_dflash_tree(&tree, prefix.len())?;
    assert_eq!(preds.len(), 15);
    // preds[i] is the target's argmax at node i; node i's token is want[i], so preds[i] == want[i+1].
    for i in 0..15 {
        assert_eq!(preds[i], want[i + 1], "chain node {i}: target argmax must equal sequential decode");
    }
    Ok(())
}

#[test]
fn branched_tree_nodes_match_sequential_along_each_path() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 tree test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let prefix = prompt(2, 5);
    let want = sequential(&g, &sc, &shard2, &prefix, 8)?;
    // Tree: 0(=want[0]) -> 1(=want[1]) -> 2(=want[2]) -> 3(=want[3]); 1 -> 4(=X) ; 0 -> 5(=Y);
    // X and Y are arbitrary other token ids (sibling branches the target will likely reject).
    let x = (want[1] + 7) % 90;
    let y = (want[0] + 11) % 90;
    let toks = vec![want[0], want[1], want[2], want[3], x, y];
    let mut tree = TreeFrame::new(&toks);
    tree.parent = [-1, 0, 1, 2, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    tree.depth = [0, 1, 2, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    tree.anc_mask = [1, 0b11, 0b111, 0b1111, 0b10011, 0b100001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    tree.save_mask = 0b11011; // nodes 0, 1, 3, 4 branch or end a branch (save states)
    let mut e = open(&g, &sc, &shard2, 1024)?;
    let first = e.prefill(&prefix, false)?;
    assert_eq!(first, want[0]);
    let preds = e.verify_dflash_tree(&tree, prefix.len())?;
    assert_eq!(preds.len(), 6);
    // Path 0-1-2-3 follows the greedy stream: each node's argmax is the next sequential token.
    assert_eq!(preds[0], want[1]);
    assert_eq!(preds[1], want[2]);
    assert_eq!(preds[2], want[3]);
    assert_eq!(preds[3], want[4]);
    // Sibling node 4 (x under node 1): its argmax equals a sequential decode of prefix + want[0] + want[1] + x.
    let mut s2 = open(&g, &sc, &shard2, 1024)?;
    let mut p = prefix.clone();
    p.extend_from_slice(&want[..2]);
    p.push(x);
    let f = s2.prefill(&p, false)?;
    assert_eq!(preds[4], f, "sibling branch node sees exactly its ancestor path");
    Ok(())
}

#[test]
fn chain_step_after_tree_verify_is_unchanged() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping qwen4 tree test: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let prefix = prompt(3, 9);
    let want = sequential(&g, &sc, &shard2, &prefix, 6)?;
    let tree = chain_tree(&want[..5]);
    let mut e = open(&g, &sc, &shard2, 1024)?;
    let first = e.prefill(&prefix, false)?;
    let _ = e.verify_dflash_tree(&tree, prefix.len())?;
    // No commit: the live state is untouched, so the plain step at pos0 is exactly the sequential one.
    let t = e.step_m1(first, prefix.len())?;
    assert_eq!(t, want[1], "tree verify must not disturb live state or frame words");
    let t2 = e.step_m1(t, prefix.len() + 1)?;
    assert_eq!(t2, want[2]);
    Ok(())
}

