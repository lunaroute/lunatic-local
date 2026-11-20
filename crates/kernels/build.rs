use std::process::Command;
fn main() {
    println!("cargo:rerun-if-changed=../vk/shaders/gemv.comp");
    let out = std::env::var("OUT_DIR").unwrap();
    let ok = Command::new("glslc")
        .args([
            "--target-env=vulkan1.3", "-O", "-o", &format!("{out}/gemv.spv"),
            "../vk/shaders/gemv.comp",
        ])
        .status()
        .expect("glslc");
    assert!(ok.success(), "glslc failed for gemv.comp");
}
