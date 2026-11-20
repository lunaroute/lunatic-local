use std::process::Command;
fn main() {
    println!("cargo:rerun-if-changed=../vk/shaders/gemv.comp");
    println!("cargo:rerun-if-changed=../vk/shaders/gemv_l4t.comp");
    let out = std::env::var("OUT_DIR").unwrap();
    // rerun-if-changed paths outside the package are silently IGNORED by
    // cargo when given as relative paths — canonicalize to absolute. A missed
    // rebuild here once shipped a stale SPIR-V while the source said otherwise.
    let vk_shaders = std::path::Path::new("../vk/shaders").canonicalize().expect("shader dir");
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv.comp").display());
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv_l4t.comp").display());
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv_tables.inc").display());

    let tables = std::fs::read_to_string(vk_shaders.join("gemv_tables.inc"))
        .expect("gemv_tables.inc");
    for shader in ["gemv", "gemv_l4t"] {
        let src = std::fs::read_to_string(vk_shaders.join(format!("{shader}.comp")))
            .expect("shader source");
        let combined = src.replace("// TABLES-HERE", &tables);
        let tmp = format!("{out}/{shader}_combined.comp");
        std::fs::write(&tmp, &combined).expect("write combined shader");
        let ok = Command::new("glslc")
            .args([
                "--target-env=vulkan1.3", "-O",
                "-o", &format!("{out}/{shader}.spv"),
                &tmp,
            ])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for {shader}");
    }
}
