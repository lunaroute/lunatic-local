//! `serve --kv-snapshot` on the HF NVFP4/FP8 Qwen4 CUDA engine: dump slot 0's KV and its prompt
//! checkpoints at shutdown, reload them into a fresh engine, and continue the conversation.
//!
//! `QWEN4_HF_DIR=/path/to/Qwen4-35B-A3B-NVFP4 CUDA_SM=sm_121a cargo test --release --locked
//!   --no-default-features --features cuda -p cuda --test qwen4_hf_kv_snapshot -- --ignored --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

use anyhow::{ensure, Context, Result};
use cuda::Qwen4Cuda;
use std::path::{Path, PathBuf};

const CTX: usize = 16384;

fn hf_dir() -> Result<PathBuf> {
    std::env::var("QWEN4_HF_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .context("set QWEN4_HF_DIR=/path/to/Qwen4-35B-A3B-NVFP4")
}

/// `QWEN4_DF2_DIR` (optional) adds the DFlash-2 drafter `serve` auto-loads next to this checkpoint.
fn draft_dir() -> Option<PathBuf> {
    std::env::var("QWEN4_DF2_DIR").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

/// `QWEN4_HF_HOST_KV=1` keeps the KV cache in UVA-mapped host RAM (`--host-kv`), the other
/// `KvBuf` backing a snapshot must copy through.
fn open(dir: &Path) -> Result<Qwen4Cuda> {
    let draft = draft_dir();
    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut opts = cuda::CudaOpts::fast(draft.is_some());
    if std::env::var("QWEN4_HF_HOST_KV").ok().as_deref() == Some("1") {
        opts.host_kv_mode = cuda::runtime::HostKvMode::ForceOn;
    }
    Qwen4Cuda::open_with_device(dir, draft.as_deref(), CTX, 1024, opts, Some("0"))
}

struct SnapshotCase {
    // Keeps the snapshot directory alive for the test's lifetime.
    _tmp: tempfile::TempDir,
    snap: PathBuf,
}

impl Drop for SnapshotCase {
    fn drop(&mut self) {
        unsafe { std::env::remove_var("LUNATIC_KV_SNAPSHOT") };
    }
}

/// Configure the next `open` to snapshot into a fresh temporary file.
fn case() -> Result<SnapshotCase> {
    let _ = hf_dir()?;
    let tmp = tempfile::tempdir()?;
    let snap = tmp.path().join("snap.kv");
    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", &snap) };
    Ok(SnapshotCase { _tmp: tmp, snap })
}

fn first_prompt(tok: &tokenizer::Tokenizer) -> Result<Vec<u32>> {
    let mut text = String::from("<|im_start|>user\nList the items, one per line, exactly as given.\n");
    for i in 0..150 {
        text.push_str(&format!("Item {i}: the quick brown fox jumps over the lazy dog {i}.\n"));
    }
    text.push_str("<|im_end|>\n<|im_start|>assistant\n");
    let ids = tok.tokenize_segment(&text, true)?;
    ensure!(ids.len() >= 600, "prompt is only {} tokens", ids.len());
    Ok(ids)
}

/// One chat turn the way `serve` drives the HF engine: the cached chat path (the plain
/// `generate_stream` never consults or fills the prompt cache).
fn generate(eng: &mut Qwen4Cuda, tok: &tokenizer::Tokenizer, ids: &[u32], n: usize) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    eng.chat_stream_with_prediction(ids, n, None, None, &mut |t| {
        if t == tok.eos() || tok.extra_stops().contains(&t) {
            return false;
        }
        out.push(t);
        out.len() < n
    })?;
    Ok(out)
}

/// Append `reply` and a new user turn to `ids`.
fn user(tok: &tokenizer::Tokenizer, ids: &mut Vec<u32>, reply: &[u32], text: &str) -> Result<()> {
    ids.extend_from_slice(reply);
    ids.extend(tok.tokenize_segment(
        &format!("<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"),
        true,
    )?);
    Ok(())
}

/// Turns 1..=3 of one conversation on `eng`; returns the prompt ids of turn 4.
fn three_turns(eng: &mut Qwen4Cuda, tok: &tokenizer::Tokenizer, t1: &[u32]) -> Result<Vec<u32>> {
    let out1 = generate(eng, tok, t1, 32)?;
    let mut ids2 = t1.to_vec();
    user(tok, &mut ids2, &out1, "Continue the list from where you stopped.")?;
    let out2 = generate(eng, tok, &ids2, 16)?;
    let mut ids3 = ids2;
    user(tok, &mut ids3, &out2, "Thanks. Now summarize the list in one sentence.")?;
    let out3 = generate(eng, tok, &ids3, 16)?;
    let mut ids4 = ids3;
    user(tok, &mut ids4, &out3, "Finally, how many items were there?")?;
    Ok(ids4)
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or(if a.len() == b.len() { None } else { Some(a.len().min(b.len())) })
}

/// Save, `reset()`, restore: turn 4 of the restored conversation hits the saved prefix and continues
/// identically to the uninterrupted run.
#[test]
#[ignore = "requires CUDA GPU and QWEN4_HF_DIR checkpoint"]
fn hf_kv_snapshot_round_trip_restores_conversation() -> Result<()> {
    let dir = hf_dir()?;
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let t1 = first_prompt(&tok)?;

    // Uninterrupted reference: three turns, then turn 4.
    let (ids4, out_a4) = {
        let mut eng = open(&dir)?;
        let ids4 = three_turns(&mut eng, &tok, &t1)?;
        let out = generate(&mut eng, &tok, &ids4, 16)?;
        (ids4, out)
    };

    // Interrupted: three turns, snapshot, reset, restore, then turn 4.
    let c = case()?;
    let mut eng = open(&dir)?;
    let ids4_b = three_turns(&mut eng, &tok, &t1)?;
    assert_eq!(ids4_b, ids4, "turn 4 must be identical in both runs");
    let live_hit = eng.reusable_prefix_len(&ids4);

    assert!(eng.save_kv_snapshot()?, "a populated conversation must save");
    let bytes = std::fs::read(&c.snap)?;
    assert!(bytes.len() > 64, "snapshot is {} bytes", bytes.len());

    eng.reset()?;
    assert_eq!(eng.last_prefix_hit(), 0);

    assert!(eng.restore_kv_snapshot()?, "the saved snapshot must restore");
    assert!(eng.reusable_prefix_len(&ids4) >= 1, "the next turn must reuse the saved conversation");
    let out_b4 = generate(&mut eng, &tok, &ids4, 16)?;
    assert!(eng.last_prefix_hit() >= live_hit, "restored hit {} < live hit {}", eng.last_prefix_hit(), live_hit);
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

/// A truncated file, a disabled path and an empty engine all leave the engine cold and the old file alone.
#[test]
#[ignore = "requires CUDA GPU and QWEN4_HF_DIR checkpoint"]
fn hf_kv_snapshot_rejects_truncation_and_cold_when_disabled() -> Result<()> {
    let dir = hf_dir()?;
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let t1 = first_prompt(&tok)?;
    let tmp = tempfile::tempdir()?;
    let snap = tmp.path().join("snap.kv");
    std::fs::write(&snap, b"old snapshot")?;

    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", "off") };
    let mut eng = open(&dir)?;
    generate(&mut eng, &tok, &t1, 4)?;
    assert!(!eng.save_kv_snapshot()?);
    assert!(!eng.restore_kv_snapshot()?);
    assert_eq!(std::fs::read(&snap)?, b"old snapshot", "a disabled snapshot must leave the old file alone");

    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", &snap) };
    let mut eng = open(&dir)?;
    assert!(!eng.restore_kv_snapshot()?, "a non-snapshot file must be rejected, cold");
    // A tiny prompt is not a conversation: nothing is written and the old file stays.
    let tiny = tok.tokenize_segment("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", true)?;
    assert!(tiny.len() < 16, "tiny prompt {} tokens", tiny.len());
    generate(&mut eng, &tok, &tiny, 4)?;
    assert!(!eng.save_kv_snapshot()?, "a sub-16-token prompt must not overwrite the snapshot");
    assert_eq!(std::fs::read(&snap)?, b"old snapshot", "a tiny prompt must leave the old file alone");
    generate(&mut eng, &tok, &t1, 8)?;
    assert!(eng.save_kv_snapshot()?);
    let full = std::fs::read(&snap)?;
    std::fs::write(&snap, &full[..full.len() / 2])?;
    let mut eng = open(&dir)?;
    assert!(!eng.restore_kv_snapshot()?, "a truncated snapshot must be rejected");
    assert_eq!(eng.last_prefix_hit(), 0);
    unsafe { std::env::remove_var("LUNATIC_KV_SNAPSHOT") };
    Ok(())
}
