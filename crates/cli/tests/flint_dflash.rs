#![cfg(feature = "vulkan")]
use std::process::Command;

#[test]
fn reject_conflicting_widths() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(["--model", "nonexistent.gguf", "--verify-pair", "--verify-four"])
        .output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("choose one verification width"));
}

#[test]
fn adaptive_needs_pair_verification() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(["--model", "nonexistent.gguf", "--adaptive"])
        .output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--adaptive requires --verify-pair"));
}

#[test]
fn missing_flint_draft_is_not_silently_ignored() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(["--model", "nonexistent.gguf", "--dflash"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--dflash requires"));
}

#[test]
#[ignore = "requires the Flint v1.1 NVFP4 and DFlash2 Q8_0 GGUFs and 22 GiB Vulkan heap"]
fn flint_draft_matches_scalar_across_partial_blocks() {
    check_draft(&[], "scalar verification: exact=34/34");
    // These graphs share a 23 GiB heap. Never run both model loads in parallel.
    if cfg!(target_os = "linux") && vk::Gpu::new().is_ok_and(|g| g.coopmat.supported && g.coopmat.f16_m == 8) {
        let log = check_draft(&["--verify-pair"], "Q8 pair: exact=34/34");
        assert!(log.contains("continuation=exact"), "{log}");
        let log = check_draft(&["--verify-four"], "Q8 four: exact=34/34");
        assert!(log.contains("continuation=exact"), "{log}");
        let log = check_draft(&["--verify-pair", "--adaptive"], "Q8 pair: exact=34/34");
        assert!(log.contains("continuation=exact") && log.contains("native_tail="), "{log}");
    }
}

fn check_draft(flags: &[&str], expected: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(flags)
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([
            "--dflash", "models/Flint-DFlash2/Flint-DFlash2-Q8_0.gguf",
            "--ctx", "2048", "--iters", "34",
            "--prompt", "Write Python code for a stable merge sort and include examples and unit tests.",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let log = String::from_utf8(output.stdout).unwrap();
    assert!(log.contains(expected) && !log.contains("accepted=0/"), "{log}");
    log
}
