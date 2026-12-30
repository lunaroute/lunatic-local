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
fn flint_dflash_rejects_unsupported_tp() {
    // TP=4 is unsupported for Flint DFlash2 on every backend (CUDA allows TP=1..2, Vulkan TP=1).
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args([
            "--model",
            "nonexistent.gguf",
            "--dflash",
            "nonexistent_draft.gguf",
            "--tp",
            "4",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("TP=1"), "unexpected stderr: {stderr}");

    #[cfg(not(feature = "cuda"))]
    {
        let out2 = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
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
        assert!(!out2.status.success());
        let err2 = String::from_utf8_lossy(&out2.stderr);
        assert!(err2.contains("TP=1"), "unexpected non-CUDA stderr: {err2}");
    }
}
