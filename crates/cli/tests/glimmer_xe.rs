#![cfg(all(target_os = "linux", feature = "vulkan"))]
use std::process::Command;

#[test]
fn glimmer_rejects_empty_benchmark() {
    let out = Command::new(env!("CARGO_BIN_EXE_perf_glimmer_xe"))
        .args(["--model", "absent.gguf", "--prompt", "Hello", "--gen", "0"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--gen"));
}

#[test]
#[ignore = "requires official GLIMMER and GLIMMER_DRAFT checkpoints and Xe3"]
fn glimmer_dflash_matches_target() {
    let run = |draft: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_perf_glimmer_xe"));
        cmd.args([
            "--model",
            &std::env::var("GLIMMER").unwrap(),
            "--prompt",
            "Write Python code for a stable merge sort and include examples and unit tests.",
            "--gen",
            "64",
        ]);
        if draft {
            cmd.arg("--dflash")
                .arg(std::env::var("GLIMMER_DRAFT").unwrap());
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    let reference = run(false);
    let draft = run(true);
    assert_eq!(reference["tokens"].as_array().unwrap().len(), 64);
    assert_eq!(draft["tokens"], reference["tokens"]);
    assert!(draft["accepted"].as_u64().unwrap() > 0);
    assert!(draft["rounds"].as_u64().unwrap() > 16);
}

#[test]
#[ignore = "requires official GLIMMER checkpoint and Xe3"]
fn glimmer_reference_tokens() {
    let out = Command::new(env!("CARGO_BIN_EXE_perf_glimmer_xe"))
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
