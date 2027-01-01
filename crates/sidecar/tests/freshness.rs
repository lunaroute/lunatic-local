mod common;
use common::{bytes, make_gguf};
use std::path::Path;

fn build_pair(dir: &Path) -> (gguf::Gguf, sidecar::Sidecar) {
    let p = dir.join("m.gguf");
    make_gguf(&p, &[("blk.0.ffn_up.weight", &[256, 256], 23, bytes(1, 256 * 136))]);
    let g = gguf::Gguf::open(&p).unwrap();
    let sc_path = dir.join("m.qsc");
    sidecar::build(&g, &sc_path, 4096).unwrap();
    (g, sidecar::Sidecar::open(&sc_path).unwrap())
}

#[test]
fn fresh_sidecar_needs_no_rebuild() {
    let tmp = tempfile::tempdir().unwrap();
    let (g, sc) = build_pair(tmp.path());
    assert!(!sc.needs_rebuild(&g));
    assert_eq!(sc.header().align, 4096);
    let e = sc.tensor("blk.0.ffn_up.weight").unwrap().clone();
    assert_eq!(sc.codes(&e).len() as u64, e.codes_len);
    assert_eq!(sc.params(&e).len() as u64, e.params_len);
}

#[test]
fn rebuild_on_mtime_change() {
    let tmp = tempfile::tempdir().unwrap();
    let (g, sc) = build_pair(tmp.path());
    let f = std::fs::OpenOptions::new().write(true).open(&g.path).unwrap();
    f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
        .unwrap();
    assert!(sc.needs_rebuild(&g), "mtime is the trigger");
}

#[test]
fn truncated_sidecar_is_detected() {
    let tmp = tempfile::tempdir().unwrap();
    let (_, sc) = build_pair(tmp.path());
    let path = sc.path().to_path_buf();
    drop(sc);
    let len = std::fs::metadata(&path).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(len - 4096).unwrap();
    assert!(sidecar::Sidecar::open(&path).is_err(), "truncation must not read as valid");
}

#[test]
fn forced_stale_mtime_does_not_cause_a_rebuild_loop() {
    let tmp = tempfile::tempdir().unwrap();
    let (g, sc) = build_pair(tmp.path());
    // rewrite the source with a different size, then put the mtime back
    let p = tmp.path().join("m.gguf");
    let mtime = std::fs::metadata(&p).unwrap().modified().unwrap();
    make_gguf(&p, &[("blk.0.ffn_up.weight", &[512, 256], 23, bytes(2, 512 * 136))]);
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_modified(mtime).unwrap();
    let g2 = gguf::Gguf::open(&p).unwrap();
    assert!(sc.needs_rebuild(&g2), "size still catches it");

    let sc2_path = tmp.path().join("m.qsc");
    sidecar::build(&g2, &sc2_path, 4096).unwrap();
    let sc2 = sidecar::Sidecar::open(&sc2_path).unwrap();
    assert!(!sc2.needs_rebuild(&g2), "exactly one rebuild, no loop");
}

#[test]
fn digest_is_forensic_only_for_freshness() {
    let tmp = tempfile::tempdir().unwrap();
    let (g, sc) = build_pair(tmp.path());
    // The parallel builder no longer hashes the source.
    assert_eq!(sc.header().src_sha256, [0u8; 32]);
    assert!(!sc.needs_rebuild(&g));
    // A sidecar from an older build carries a digest; identical size, mtime and inode keep it fresh.
    let mut old = sc.header().clone();
    old.src_sha256 = [0xAB; 32];
    let path = tmp.path().join("m.qsc");
    let mut bytes = std::fs::read(&path).unwrap();
    let hdr = old.to_bytes();
    assert_eq!(hdr.len(), sc.header().to_bytes().len(), "fixed-size digest keeps the header length");
    bytes[..hdr.len()].copy_from_slice(&hdr);
    std::fs::write(&path, &bytes).unwrap();
    let old_sc = sidecar::Sidecar::open(&path).unwrap();
    assert_eq!(old_sc.header().src_sha256, [0xAB; 32]);
    assert!(!old_sc.needs_rebuild(&g), "a nonzero digest does not force a rebuild");
}

