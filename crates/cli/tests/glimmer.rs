#![cfg(all(target_os = "linux", feature = "vulkan"))]
use std::process::Command;

#[test]
fn glimmer_rejects_empty_benchmark() {
    let out = Command::new(env!("CARGO_BIN_EXE_perf_glimmer"))
        .args(["--model", "absent.gguf", "--prompt", "Hello", "--gen", "0"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--gen"));
}

#[test]
#[ignore = "requires official GLIMMER checkpoint and Xe3"]
fn glimmer_reference_tokens() {
    let out = Command::new(env!("CARGO_BIN_EXE_perf_glimmer"))
        .args([
            "--model",
            &std::env::var("GLIMMER").unwrap(),
            "--prompt",
            "The capital of France is",
            "--gen",
            "8",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        run["prompt_ids"],
        serde_json::json!([200000, 954, 7963, 323, 11698, 373])
    );
    assert_eq!(
        run["tokens"],
        serde_json::json!([13796, 26, 589, 7963, 323, 11698, 373, 13796])
    );
}
