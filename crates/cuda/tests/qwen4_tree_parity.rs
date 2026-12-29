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


#[test]
fn accept_tree_path_walks_matching_children() {
    use cuda::qwen4::accept_tree_path;
    // 0 -> 1 -> 2 -> 3 ; 1 -> 4 ; 0 -> 5
    let mut tree = TreeFrame::new(&[10, 11, 12, 13, 14, 15]);
    tree.parent = [-1, 0, 1, 2, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    // Target argmax at each node: at 0 -> 11 (matches child 1), at 1 -> 14 (matches child 4, not 2), at 4 -> 99 (no child) bonus.
    let preds = [11, 14, 0, 0, 99, 0];
    let (path, acc) = accept_tree_path(&tree, &preds);
    assert_eq!(path, vec![0, 1, 4]);
    assert_eq!(acc, vec![10, 11, 14, 99]);
    // Root mismatch: bonus only.
    let preds2 = [77, 0, 0, 0, 0, 0];
    let (path, acc) = accept_tree_path(&tree, &preds2);
    assert_eq!(path, vec![0]);
    assert_eq!(acc, vec![10, 77]);
}

fn kv_bytes(e: &Qwen4Cuda, layer: usize, n_pos: usize) -> Result<Vec<u8>> {
    e.debug_read_kv_layer(layer, n_pos)
}

#[test]
fn branched_tree_commit_matches_fresh_sequential_engine() -> Result<()> {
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
    let x = (want[1] + 7) % 90;
    let toks = vec![want[0], want[1], x, want[2]];
    let mut tree = TreeFrame::new(&toks);
    // 0 -> 1 -> 2 (x, sibling) ; 1 -> 3 (continues the greedy path). Accepted path is 0,1,3 — not the DFS prefix.
    tree.parent = [-1, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    tree.depth = [0, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    tree.anc_mask = [1, 0b11, 0b111, 0b1011, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    tree.save_mask = 0b1111;
    let mut e = open(&g, &sc, &shard2, 1024)?;
    let first = e.prefill(&prefix, false)?;
    assert_eq!(first, want[0]);
    let preds = e.verify_dflash_tree(&tree, prefix.len())?;
    assert_eq!(preds[1], want[2], "at node 1 the target wants the greedy continuation");
    assert_eq!(preds[3], want[3]);
    let (path, acc) = cuda::qwen4::accept_tree_path(&tree, &preds);
    assert_eq!(path, vec![0, 1, 3], "the sibling x is rejected, the greedy child accepted");
    assert_eq!(acc, vec![want[0], want[1], want[2], want[3]]);
    e.commit_dflash_tree_path(prefix.len(), &path, &acc)?;
    // Reference: a fresh engine that decoded the accepted tokens sequentially from the same prompt.
    let mut r = open(&g, &sc, &shard2, 1024)?;
    let mut p = prefix.clone();
    p.extend_from_slice(&acc[..3]); // tokens with KV rows: anchor + 2 verified
    let mut tok = r.prefill(&p, false)?;
    assert_eq!(tok, acc[3], "bonus token equals the sequential argmax after the kept rows");
    // Next steps agree token-for-token and the kept KV rows are byte-identical.
    let mut next = acc[3];
    for i in 0..4 {
        let a = e.step_m1(next, prefix.len() + 3 + i)?;
        let b = r.step_m1(next, p.len() + i)?;
        assert_eq!(a, b, "post-commit decode step {i}");
        next = a;
    }
    for layer in 0..e.num_qsa_layers() {
        assert_eq!(kv_bytes(&e, layer, 6)?, kv_bytes(&r, layer, 6)?, "KV layer {layer} after commit");
    }
    Ok(())
}

#[test]
fn commit_full_prefix_path_replays_in_place() -> Result<()> {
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
    let want = sequential(&g, &sc, &shard2, &prefix, 6)?;
    let tree = chain_tree(&want[..5]);
    let mut e = open(&g, &sc, &shard2, 1024)?;
    let first = e.prefill(&prefix, false)?;
    let live = e.debug_live_slot();
    let preds = e.verify_dflash_tree(&tree, prefix.len())?;
    let (path, acc) = cuda::qwen4::accept_tree_path(&tree, &preds);
    assert!(path.iter().enumerate().all(|(r, &n)| r == n), "chain tree accepts the DFS prefix");
    e.commit_dflash_tree_path(prefix.len(), &path, &acc)?;
    assert_eq!(e.debug_live_slot(), live, "a tree commit never swaps the ring bank");
    let mut r = open(&g, &sc, &shard2, 1024)?;
    let mut p = prefix.clone();
    p.extend_from_slice(&acc[..path.len()]);
    let mut tok = r.prefill(&p, false)?;
    assert_eq!(tok, acc[path.len()]);
    let _ = first;
    for layer in 0..e.num_qsa_layers() {
        assert_eq!(kv_bytes(&e, layer, 6)?, kv_bytes(&r, layer, 6)?, "KV layer {layer}");
    }
    for i in 0..3 {
        let a = e.step_m1(tok, prefix.len() + path.len() + i)?;
        let b = r.step_m1(tok, p.len() + i)?;
        assert_eq!(a, b);
        tok = a;
    }
    Ok(())
}

#[test]
fn tree_round_allowed_gates() -> Result<()> {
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
    let e = open(&g, &sc, &shard2, 1024)?;
    // Toy `top_blk * 4` = 16: depth 7 fits from pos 9 but not from pos 10; a BurstEdit round never does.
    assert!(e.tree_round_allowed(9, 7, false));
    assert!(!e.tree_round_allowed(10, 7, false), "dense range ends at top_blk * 4");
    assert!(!e.tree_round_allowed(0, 7, true), "BurstEdit rounds stay on the chain");
    Ok(())
}

fn build_toy_qwen4_drafter(dir: &std::path::Path, n_embd: u32, vocab: u32) -> Result<std::path::PathBuf> {
    // A DFlash-2 selector drafter shaped for the toy Qwen4 target (taps at trunk layers 0 and 1).
    let p = dir.join("dflash-toy.gguf");
    common::write_toy_dflash2_selector(&p, 2, n_embd, n_embd * 2, 4, 2, 128, 64, vocab, &[0, 1], quant::Canonical::Q8, 8, 16)?;
    Ok(p)
}

#[test]
fn tree_rounds_match_plain_greedy_and_chain_when_disabled() -> Result<()> {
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
    let n_embd = 64u32;
    let vocab = 96u32;
    let df_p = build_toy_qwen4_drafter(tmp.path(), n_embd, vocab)?;
    let g_df = gguf::Gguf::open(&df_p)?;
    let df_sc_path = df_p.with_extension("qsc");
    sidecar::build(&g_df, &df_sc_path, 4096)?;
    let prefix = prompt(3, 4);
    // Plain greedy reference.
    let mut plain = open(&g, &sc, &shard2, 1024)?;
    let want = {
        let mut out = Vec::new();
        let mut t = plain.prefill(&prefix, false)?;
        out.push(t);
        for i in 0..30 {
            t = plain.step_m1(t, prefix.len() + i)?;
            out.push(t);
        }
        out
    };
    let saved = std::env::var_os("LUNATIC_Q4_TREE");
    let run = |tree: bool| -> Result<Vec<u32>> {
        // Driver gate is the environment switch (`LUNATIC_Q4_TREE`), not the drafter's calibration flag.
        unsafe { std::env::set_var("LUNATIC_Q4_TREE", if tree { "1" } else { "0" }) };
        let mut e = open(&g, &sc, &shard2, 1024)?;
        e.attach_dflash_with_tree(&df_p, &g, &sc, tree)?;
        let mut out = Vec::new();
        let stats = e.generate_stream_dflash(&prefix, 32, &mut |t| {
            out.push(t);
            true
        })?;
        eprintln!("tree={tree}: rounds {} drafted {} accepted {}", stats.rounds, stats.drafted, stats.accepted);
        Ok(out)
    };
    let on = run(true)?;
    let off = run(false);
    match saved {
        Some(v) => unsafe { std::env::set_var("LUNATIC_Q4_TREE", v) },
        None => unsafe { std::env::remove_var("LUNATIC_Q4_TREE") },
    }
    let off = off?;
    // Exactness is asserted over the dense range (the toy's sparse range starts at pos 18); beyond it the
    // pre-existing chain path's indexer bookkeeping after partial accepts is not exact (see
    // `chain_partial_accept_beyond_dense_range_is_inexact`).
    assert_eq!(&on[..16], &want[..16], "tree rounds are exact greedy decode");
    assert_eq!(&off[..16], &want[..16], "chain rounds are exact greedy decode");
    eprintln!("beyond the dense range: tree==plain {} chain==plain {}", &on[16..31] == &want[16..31], &off[16..31] == &want[16..31]);
    Ok(())
}

/// Documents a pre-existing limitation of the chain DFlash path (not introduced by tree verification):
/// after a partially accepted chain verify whose rows completed a 4-token indexer pool block beyond the
/// accepted prefix, the stale pooled keys are never rebuilt, so sparse-range decode can diverge from
/// plain greedy. Trees repair this at commit (`commit_dflash_tree_path`); the chain does not yet.
#[test]
fn chain_partial_accept_beyond_dense_range_is_inexact() -> Result<()> {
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
    let df_p = build_toy_qwen4_drafter(tmp.path(), 64, 96)?;
    let prefix = prompt(20, 4);
    let mut plain = open(&g, &sc, &shard2, 1024)?;
    let want = {
        let mut out = Vec::new();
        let mut t = plain.prefill(&prefix, false)?;
        out.push(t);
        for i in 0..30 {
            t = plain.step_m1(t, prefix.len() + i)?;
            out.push(t);
        }
        out
    };
    let saved = std::env::var_os("LUNATIC_Q4_TREE");
    unsafe { std::env::set_var("LUNATIC_Q4_TREE", "0") };
    let mut e = open(&g, &sc, &shard2, 1024)?;
    e.attach_dflash_with_tree(&df_p, &g, &sc, false)?;
    let mut out = Vec::new();
    let _ = e.generate_stream_dflash(&prefix, 32, &mut |t| {
        out.push(t);
        true
    })?;
    match saved {
        Some(v) => unsafe { std::env::set_var("LUNATIC_Q4_TREE", v) },
        None => unsafe { std::env::remove_var("LUNATIC_Q4_TREE") },
    }
    let first_div = (0..out.len().min(want.len())).find(|&i| out[i] != want[i]);
    eprintln!("chain vs plain greedy: first divergence at token {first_div:?} (pos {}+)", prefix.len());
    Ok(())
}

