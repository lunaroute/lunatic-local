use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let shader_dir = Path::new("shaders");

    let entries = std::fs::read_dir(shader_dir).expect("shaders dir missing");
    for entry in entries {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("comp") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let out = format!("{}/{}.spv", out_dir, stem);

        // -O for optimization, explicit target env for Vulkan 1.3-era features
        let status = Command::new("glslc")
            .args([
                "--target-env=vulkan1.3",
                "-O",
                "-o",
                &out,
                path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to run glslc");

        if !status.success() {
            panic!("glslc failed for {:?}", path);
        }
        println!("cargo:rerun-if-changed={}", path.display());
    }
}
