//! `serve --kv-snapshot` on the GGUF Qwen4 CUDA engine: dump the live conversation at shutdown,
//! reload it into a fresh engine state, and continue from it.
//!
//! `QWEN4_GGUF_PATH=/path/to/Qwen4-35B-A3B-*-00001-of-00002.gguf CUDA_SM=sm_121a cargo test --release --locked
//!   --no-default-features --features cuda -p cuda --test qwen4_kv_snapshot -- --ignored --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

use anyhow::{ensure, Context, Result};
use cuda::CudaEngine;
use std::path::{Path, PathBuf};

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

const CTX: usize = 16384;

fn open(gguf: &Path, ctx: usize) -> Result<CudaEngine> {
    CudaEngine::open_auto(gguf, None, ctx, 512, cuda::CudaOpts::fast(false), 1, 1, Some("0"))
}

/// Same checkpoint with the inline MTP head loaded (`blk.N.nextn` or a sibling `MTP/mtp-*.gguf`),
/// which keeps auxiliary MTP KV rows beside the trunk KV.
fn open_with_mtp(gguf: &Path) -> Result<CudaEngine> {
    // The engine prefers an auto-discovered DFlash drafter over the MTP head; ask for the head.
    unsafe { std::env::set_var("LUNATIC_NO_DFLASH", "1") };
    let eng = CudaEngine::open_auto(gguf, None, CTX, 512, cuda::CudaOpts::fast(true), 1, 1, Some("0"));
    unsafe { std::env::remove_var("LUNATIC_NO_DFLASH") };
    let eng = eng?;
    assert!(eng.has_mtp(), "set QWEN4_GGUF_PATH to a checkpoint with an MTP head");
    Ok(eng)
}

/// A ~600-token prompt of numbered lines: long enough for anchors, not degenerate for greedy decode.
fn prompt(gguf: &Path) -> Result<Vec<u32>> {
    let g = gguf::Gguf::open(gguf)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let mut text = String::from("<|im_start|>user\nList the items, one per line, exactly as given.\n");
    for i in 0..150 {
        text.push_str(&format!("Item {i}: the quick brown fox jumps over the lazy dog {i}.\n"));
    }
    text.push_str("<|im_end|>\n<|im_start|>assistant\n");
    let ids = tok.tokenize_segment(&text, true)?;
    ensure!(ids.len() >= 600, "prompt is only {} tokens", ids.len());
    Ok(ids)
}

/// One chat turn the way `serve` drives the engine: restore the reusable prefix, then generate
/// from the remaining suffix (the engine itself appends whatever it is handed).
fn generate(eng: &mut CudaEngine, ids: &[u32], n: usize) -> Result<Vec<u32>> {
    let hit = eng.restore_prefix_or_reset(ids, false)?;
    assert!(hit < ids.len(), "prompt {} fully cached (hit {hit}); a final token must remain", ids.len());
    let (out, _) = eng.generate_stream(&ids[hit..], n, None, &mut |_| true)?;
    Ok(out)
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or(if a.len() == b.len() { None } else { Some(a.len().min(b.len())) })
}

struct SnapshotCase {
    // Keeps the snapshot directory alive for the test's lifetime.
    _tmp: tempfile::TempDir,
    gguf: PathBuf,
    snap: PathBuf,
}

impl Drop for SnapshotCase {
    fn drop(&mut self) {
        unsafe { std::env::remove_var("LUNATIC_KV_SNAPSHOT") };
    }
}

fn case() -> Result<SnapshotCase> {
    let gguf = env_path("QWEN4_GGUF_PATH")
        .with_context(|| "set QWEN4_GGUF_PATH=/path/to/Qwen4-35B-A3B-*-00001-of-00002.gguf")?;
    let tmp = tempfile::tempdir()?;
    let snap = tmp.path().join("snap.kv");
    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", &snap) };
    Ok(SnapshotCase { _tmp: tmp, gguf, snap })
}

fn extend(tok: &tokenizer::Tokenizer, ids: &mut Vec<u32>, reply: &[u32], user: &str) -> Result<()> {
    ids.extend_from_slice(reply);
    ids.extend(tok.tokenize_segment(
        &format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
        true,
    )?);
    Ok(())
}

/// Drive turns 1..=3 on `eng`, returning the ids of turn 4's prompt.
fn run_three_turns(eng: &mut CudaEngine, gguf: &Path, t1: &[u32]) -> Result<Vec<u32>> {
    let g = gguf::Gguf::open(gguf)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let out1 = generate(eng, t1, 32)?;
    let ids2 = {
        let mut v = t1.to_vec();
        extend(&tok, &mut v, &out1, "Continue the list from where you stopped.")?;
        v
    };
    let out2 = generate(eng, &ids2, 16)?;
    let ids3 = {
        let mut v = ids2.clone();
        extend(&tok, &mut v, &out2, "Thanks. Now summarize the list in one sentence.")?;
        v
    };
    let out3 = generate(eng, &ids3, 16)?;
    let mut ids4 = ids3;
    extend(&tok, &mut ids4, &out3, "Finally, how many items were there?")?;
    Ok(ids4)
}

/// Save, `reset()`, restore: the engine reports the same prefix reuse for the next turn as the
/// un-reset engine did, and the next turn's continuation is identical to the uninterrupted run.
#[test]
#[ignore = "requires CUDA GPU and QWEN4_GGUF_PATH checkpoint"]
fn gguf_kv_snapshot_round_trip_restores_conversation() -> Result<()> {
    let c = case()?;
    let t1 = prompt(&c.gguf)?;

    // Uninterrupted reference: three turns, then turn 4.
    let (ids4, out_a4) = {
        let mut eng = open(&c.gguf, CTX)?;
        let ids4 = run_three_turns(&mut eng, &c.gguf, &t1)?;
        let out = generate(&mut eng, &ids4, 16)?;
        (ids4, out)
    };

    // Interrupted: three turns, snapshot at the same point, reset, restore, then turn 4.
    let mut eng = open(&c.gguf, CTX)?;
    let ids4_b = run_three_turns(&mut eng, &c.gguf, &t1)?;
    assert_eq!(ids4_b, ids4, "turn 4 must be identical in both runs");
    let live_hit = eng.reusable_prefix_len(&ids4);
    let saved_hist = eng.tok_hist().to_vec();
    assert!(eng.save_kv_snapshot()?, "a populated conversation must save");
    let bytes = std::fs::read(&c.snap)?;
    assert!(bytes.len() > 64, "snapshot is {} bytes", bytes.len());

    eng.reset()?;
    assert!(eng.tok_hist().is_empty());
    assert_eq!(eng.reusable_prefix_len(&ids4), 0, "reset must drop the prefix");

    assert!(eng.restore_kv_snapshot()?, "the saved snapshot must restore");
    assert_eq!(eng.tok_hist(), saved_hist);
    let hit = eng.reusable_prefix_len(&ids4);
    assert_eq!(hit, live_hit, "restored engine must reuse the same prefix as before the reset");
    assert!(hit > 0, "the next turn must reuse the saved conversation");
    let out_b4 = generate(&mut eng, &ids4, 16)?;
    if out_a4 != out_b4 {
        panic!(
            "restored continuation differs from the uninterrupted run at token {:?}: {:?} vs {:?}",
            first_diff(&out_a4, &out_b4),
            &out_a4[..out_a4.len().min(8)],
            &out_b4[..out_b4.len().min(8)]
        );
    }
    Ok(())
}

/// Inline-MTP engines keep MTP KV rows beside the trunk rows; a snapshot written from one must
/// restore into one (the layout comes from the file, not the engine's pre-restore state).
#[test]
#[ignore = "requires CUDA GPU and QWEN4_GGUF_PATH checkpoint with an MTP head"]
fn gguf_kv_snapshot_round_trip_with_inline_mtp() -> Result<()> {
    let c = case()?;
    let t1 = prompt(&c.gguf)?;
    let (ids4, out_a4) = {
        let mut eng = open_with_mtp(&c.gguf)?;
        let ids4 = run_three_turns(&mut eng, &c.gguf, &t1)?;
        let out = generate(&mut eng, &ids4, 16)?;
        (ids4, out)
    };
    let mut eng = open_with_mtp(&c.gguf)?;
    let ids4_b = run_three_turns(&mut eng, &c.gguf, &t1)?;
    assert_eq!(ids4_b, ids4);
    assert!(eng.save_kv_snapshot()?, "a populated MTP conversation must save");
    eng.reset()?;
    assert!(eng.restore_kv_snapshot()?, "an MTP snapshot must restore into an MTP engine");
    assert!(eng.reusable_prefix_len(&ids4) > 0, "the next turn must reuse the saved conversation");
    let out_b4 = generate(&mut eng, &ids4, 16)?;
    assert_eq!(out_a4, out_b4, "restored continuation differs at {:?}", first_diff(&out_a4, &out_b4));
    Ok(())
}

/// Another model file, a smaller `--ctx`, a truncated file and a disabled/missing path all start cold.
#[test]
#[ignore = "requires CUDA GPU and QWEN4_GGUF_PATH checkpoint"]
fn gguf_kv_snapshot_rejects_other_model_ctx_and_truncation() -> Result<()> {
    let c = case()?;
    let prompt = prompt(&c.gguf)?;
    let saved_hist = {
        let mut eng = open(&c.gguf, CTX)?;
        generate(&mut eng, &prompt, 8)?;
        assert!(eng.save_kv_snapshot()?);
        eng.tok_hist().to_vec()
    };
    let full0 = std::fs::read(&c.snap)?;
    // Another model: a snapshot whose header names a different model file.
    let mut foreign = std::fs::read(&c.snap)?;
    foreign[16] ^= 0x01; // header word 2 = model file-name hash
    std::fs::write(&c.snap, &foreign)?;
    let mut eng = open(&c.gguf, CTX)?;
    assert!(!eng.restore_kv_snapshot()?, "a snapshot for another model must be rejected");
    assert!(eng.tok_hist().is_empty());
    std::fs::write(&c.snap, &full0)?;

    // Smaller context.
    let mut eng = open(&c.gguf, 2048)?;
    assert!(!eng.restore_kv_snapshot()?, "a snapshot written at a larger ctx must be rejected");
    assert!(eng.tok_hist().is_empty());

    // Truncated file.
    let mut eng = open(&c.gguf, CTX)?;
    let full = std::fs::read(&c.snap)?;
    std::fs::write(&c.snap, &full[..full.len() / 2])?;
    assert!(!eng.restore_kv_snapshot()?, "a truncated snapshot must be rejected");
    assert!(eng.tok_hist().is_empty());
    std::fs::write(&c.snap, &full)?;
    assert!(eng.restore_kv_snapshot()?);
    assert_eq!(eng.tok_hist(), saved_hist);
    Ok(())
}

/// `off` (what the proxy sends to models without `kv_cache`) and a missing file never touch disk or warn.
#[test]
#[ignore = "requires CUDA GPU and QWEN4_GGUF_PATH checkpoint"]
fn gguf_kv_snapshot_ignores_disabled_and_missing() -> Result<()> {
    let gguf = env_path("QWEN4_GGUF_PATH").context("set QWEN4_GGUF_PATH")?;
    let prompt = prompt(&gguf)?;
    let tmp = tempfile::tempdir()?;
    let snap = tmp.path().join("snap.kv");
    std::fs::write(&snap, b"old snapshot")?;
    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", "off") };
    let mut eng = open(&gguf, CTX)?;
    generate(&mut eng, &prompt, 4)?;
    assert!(!eng.save_kv_snapshot()?);
    assert!(!eng.restore_kv_snapshot()?);
    assert_eq!(std::fs::read(&snap)?, b"old snapshot", "a disabled snapshot must leave the old file alone");

    let missing = tmp.path().join("missing").join("snap.kv");
    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", &missing) };
    let mut eng = open(&gguf, CTX)?;
    assert!(!eng.restore_kv_snapshot()?, "a missing file is an ordinary cold start");
    assert!(eng.tok_hist().is_empty());
    unsafe { std::env::remove_var("LUNATIC_KV_SNAPSHOT") };
    Ok(())
}
