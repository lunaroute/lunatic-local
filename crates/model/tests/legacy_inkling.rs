//! An Inkling-2 GGUF from before the `inkling2_loop` conversion (`general.architecture =
//! "inkling2"`, now under `Old_Support/` in unsloth/Inkling-2-Mini-GGUF) must fail with an
//! error that names the cause and the fix, not "this engine speaks qwen35 only".

use gguf::Gguf;
use model::Config;
use std::io::Write;
use tempfile::NamedTempFile;

/// A GGUF v3 file holding only `general.architecture` (no tensors).
fn header_only_gguf(arch: &str) -> NamedTempFile {
    let key = "general.architecture";
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&0u64.to_le_bytes()); // tensor count
    b.extend_from_slice(&1u64.to_le_bytes()); // kv count
    b.extend_from_slice(&(key.len() as u64).to_le_bytes());
    b.extend_from_slice(key.as_bytes());
    b.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    b.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    b.extend_from_slice(arch.as_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    let mut f = NamedTempFile::new().unwrap();
    f.write_all(&b).unwrap();
    f.flush().unwrap();
    f
}

#[test]
fn old_format_inkling_names_the_cause_and_the_fix() {
    let f = header_only_gguf("inkling2");
    let g = Gguf::open(f.path()).unwrap();
    let err = format!("{:#}", Config::from_gguf(&g).unwrap_err());
    assert!(err.contains("predates the `inkling2_loop` format"), "got: {err}");
    assert!(err.contains("unsloth/Inkling-2-Mini-GGUF"), "got: {err}");
    assert!(err.contains("not Old_Support/"), "got: {err}");
    assert!(!err.contains("qwen35 only"), "still names the wrong cause: {err}");
}

#[test]
fn early_check_rejects_only_the_old_inkling_arch() {
    let err = format!("{:#}", model::config::ensure_loadable_arch("inkling2").unwrap_err());
    assert!(err.contains("predates the `inkling2_loop` format"), "got: {err}");
    for ok in ["inkling2_loop", "qwen35", "qwen4exp", "flint"] {
        model::config::ensure_loadable_arch(ok).unwrap_or_else(|e| panic!("{ok} rejected: {e:#}"));
    }
}

#[test]
fn other_unknown_archs_keep_the_generic_error() {
    let f = header_only_gguf("llama");
    let g = Gguf::open(f.path()).unwrap();
    let err = format!("{:#}", Config::from_gguf(&g).unwrap_err());
    assert!(err.contains("unsupported architecture \"llama\""), "got: {err}");
    assert!(!err.contains("inkling2_loop"), "got: {err}");
}
