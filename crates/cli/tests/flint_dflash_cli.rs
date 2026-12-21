use std::process::Command;

#[test]
fn missing_flint_draft_path_is_rejected() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(["--model", "nonexistent.gguf", "--dflash"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--dflash requires"), "unexpected stderr: {stderr}");
}

#[test]
fn flint_dflash_rejects_tp_greater_than_one() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args([
            "--model",
            "nonexistent.gguf",
            "--dflash",
            "nonexistent_draft.gguf",
            "--tp",
            "2",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("TP=1"), "unexpected stderr: {stderr}");
}
