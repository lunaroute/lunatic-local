use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out_dir = std::env::var("OUT_DIR").unwrap();
    for entry in std::fs::read_dir("shaders").expect("shaders dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("comp") {
            continue;
        }
        // the GEMV shaders need gemv_tables.inc spliced in first; the
        // kernels crate owns their compilation, and elementwise.comp with it
        if path.file_stem().and_then(|s| s.to_str()).unwrap_or("").starts_with("gemv")
            || path.file_stem().and_then(|s| s.to_str()).unwrap_or("").starts_with("gemm")
            || path.file_stem().and_then(|s| s.to_str()).unwrap_or("") == "elementwise"
            || path.file_stem().and_then(|s| s.to_str()).unwrap_or("") == "deltarule"
            || path.file_stem().and_then(|s| s.to_str()).unwrap_or("") == "attn"
            || path.file_stem().and_then(|s| s.to_str()).unwrap_or("") == "gemv_kq" {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.canonicalize().unwrap().display());
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let out = format!("{out_dir}/{stem}.spv");
        let ok = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-o", &out, path.to_str().unwrap()])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for {}", path.display());
        println!("cargo:rerun-if-changed={}", path.display());
    }
}
