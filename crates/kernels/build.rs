use std::process::Command;
fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    // rerun-if-changed paths outside the package are silently IGNORED by
    // cargo when given as relative paths — canonicalize to absolute. A missed
    // rebuild here once shipped a stale SPIR-V while the source said otherwise.
    let vk_shaders = std::path::Path::new("../vk/shaders").canonicalize().expect("shader dir");
    // The kernels crate owns the GEMV + decode-graph shaders; vk's build.rs
    // compiles only its harness shaders (bw_read, probe).
    let owned = [
        "gemv", "gemv_l4t", "gemv_iq3", "elementwise", "deltarule", "attn", "gemv_kq",
        "gemv_q8", "gemv_nvfp4_id", "gemv_id_misc", "ink_ops", "ink_attn", "ink_attn_prefill",
        "ink_attn_prefill_wmma", "ink_kv_prep", "dspark_ops", "gemm_f32", "gemm_q8", "gemm_q8_wmma",
        "gemm_kq", "gemm_kq_wmma", "gemm_nvfp4_moe", "gemm_nvfp4_moe_wmma", "gemm_misc_moe", "gemm_misc_moe_wmma",
        "qwen4_ops", "qwen4_gdn", "qwen4_qsa", "qwen4_mm", "qwen4_moe_mm",
        "qwen4_gdn_chunk", "qwen4_qsa_fa", "qwen4_qsa_fa_sparse", "qwen4_qsa_dec_xmx", "qwen4_qsa_idx", "qwen4_pf_ops",
        "flint_ops", "flint_attn", "flint_attn_wmma", "vit_ops", "vit_fa_xmx",
    ];
    for s in &owned {
        println!("cargo:rerun-if-changed={}", vk_shaders.join(format!("{s}.comp")).display());
    }
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv_tables.inc").display());

    let tables = std::fs::read_to_string(vk_shaders.join("gemv_tables.inc"))
        .expect("gemv_tables.inc");
    for shader in owned {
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
    // Compile AMD RDNA 3 / 3.5 Wave32 (16x16x16 WMMA) variants of qwen4_mm & qwen4_moe_mm!
    for shader in ["qwen4_mm", "qwen4_moe_mm"] {
        let tmp = format!("{out}/{shader}_combined.comp");
        let ok = Command::new("glslc")
            .args([
                "--target-env=vulkan1.3", "-O", "-DRDNA3_WMMA=1",
                "-o", &format!("{out}/{shader}_wmma.spv"),
                &tmp,
            ])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for {shader}_wmma");
    }
}
