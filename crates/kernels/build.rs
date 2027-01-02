const OWNED: &[&str] = &[
    "gemv", "gemv_l4t", "gemv_iq3", "elementwise", "deltarule", "attn", "gemv_kq",
    "gemv_q8", "gemv_nvfp4_id", "gemv_id_misc", "ink_ops", "ink_attn", "ink_attn_prefill",
    "ink_attn_prefill_wmma", "ink_kv_prep", "dspark_ops", "gemm_f32", "gemm_q8", "gemm_q8_wmma",
    "gemm_kq", "gemm_kq_wmma", "gemm_kq_xmx", "gemm_kq_q6k_xmx", "gemm_decider_i8_128", "gemm_nvfp4_moe", "gemm_nvfp4_moe_wmma", "gemm_misc_moe", "gemm_misc_moe_wmma",
    "qwen4_ops", "qwen4_gdn", "qwen4_qsa", "qwen4_mm", "qwen4_moe_mm",
    "qwen4_gdn_chunk", "qwen4_gdn_chunk_wmma", "qwen4_qsa_fa", "qwen4_qsa_fa_wmma", "qwen4_qsa_fa_sparse", "qwen4_qsa_dec_xmx", "qwen4_qsa_idx", "qwen4_pf_ops",
    "flint_ops", "flint_attn", "flint_attn_wmma", "glimmer_ops", "vit_ops", "vit_fa_xmx", "q6kp_screen",
    "nemotron_decision_ops", "nemotron_decision_attn", "pplx_lora_b_add",
    "nemotron_h_ops", "nemotron_h_attn", "nemotron_h_moe_mm", "nemotron_h_ssd_chunk", "pee_mm_generic",
    "voice_id_ops", "voice_id_fbank", "caramel_vk", "caramel_voc", "caramel_xmx", "caramel_wmma",
];

// Shaders with a native `.metal` port: the `LUNATIC_*_NATIVE=0` fallback blob
// (`{shader}_sc.spv`) is built from the same `.comp` source, not a pinned copy.
const SC_FALLBACK: &[&str] = &[
    "gemv", "ink_ops", "ink_attn", "ink_attn_prefill", "ink_kv_prep", "dspark_ops",
    "gemm_f32", "gemm_misc_moe", "flint_ops", "vit_ops", "qwen4_pf_ops", "q6kp_screen",
];

#[cfg(not(target_os = "macos"))]
fn main() {
    use std::process::Command;
    let out = std::env::var("OUT_DIR").unwrap();
    let vk_shaders = std::path::Path::new("../vk/shaders").canonicalize().expect("shader dir");
    println!("cargo:rerun-if-changed={}", vk_shaders.join("asr_common.glsl").display());
    println!("cargo:rerun-if-changed={}", vk_shaders.join("diar_gelu.glsl").display());
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv_tables.inc").display());

    let tables = std::fs::read_to_string(vk_shaders.join("gemv_tables.inc"))
        .expect("gemv_tables.inc");
    for shader in OWNED.iter().copied().chain(["glimmer", "glimmer_verify", "asr_attn_xmx", "diar_attn_wmma", "pee_attn_d128", "nemotron_pee_ops", "cohere_asr_ops", "nemotron_asr_ops", "whisper_ops", "nemotron3_diar_ops", "vit_rope_wmma", "dflash35", "qwen4_qsa_dec_wave32", "hunyuan_attn", "tts_ops", "tts_conv", "tts_sampler"]) {
        println!("cargo:rerun-if-changed={}", vk_shaders.join(format!("{shader}.comp")).display());
        let src = std::fs::read_to_string(vk_shaders.join(format!("{shader}.comp")))
            .expect("shader source");
        let combined = src.replace("// TABLES-HERE", &tables);
        let tmp = format!("{out}/{shader}_combined.comp");
        std::fs::write(&tmp, &combined).expect("write combined shader");
        let ok = Command::new("glslc")
            .arg(format!("-I{}", vk_shaders.display()))
            .args([
                "--target-env=vulkan1.3", "-O",
                "-o", &format!("{out}/{shader}.spv"),
                &tmp,
            ])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for {shader}");
    }
    for shader in SC_FALLBACK {
        std::fs::copy(format!("{out}/{shader}.spv"), format!("{out}/{shader}_sc.spv"))
            .unwrap_or_else(|e| panic!("copy {shader}.spv -> {shader}_sc.spv: {e}"));
    }
    // Compile backend-specific variants without changing the generic pipelines.
    for (shader, variant, flags) in [
        ("qwen4_mm", "wmma", &["-DRDNA3_WMMA=1"][..]),
        ("qwen4_mm", "diar", &["-DDIAR_GELU=1"]),
        ("qwen4_mm", "diar_residual", &["-DDIAR_RESIDUAL=1"]),
        ("qwen4_mm", "diar_qkv_rope", &["-DDIAR_QKV_ROPE=1"]),
        ("qwen4_mm", "diar_wmma", &["-DRDNA3_WMMA=1", "-DDIAR_GELU=1"]),
        ("qwen4_mm", "diar_residual_wmma", &["-DRDNA3_WMMA=1", "-DDIAR_RESIDUAL=1"]),
        ("qwen4_mm", "diar_qkv_rope_wmma", &["-DRDNA3_WMMA=1", "-DDIAR_QKV_ROPE=1"]),
        ("qwen4_mm", "f16_rne_wmma", &["-DRDNA3_WMMA=1", "-DDIAR_F16_RNE=1"]),
        ("qwen4_moe_mm", "wmma", &["-DRDNA3_WMMA=1"]),
        ("nemotron_h_moe_mm", "wmma", &["-DRDNA3_WMMA=1"]),
        ("qwen4_qsa_idx", "wmma", &["-DRDNA3_WMMA=1"]),
        ("gemm_kq_xmx", "t128", &["-DXMX_T128=1"]),
        ("gemm_kq_q6k_xmx", "t128", &["-DXMX_T128=1"]),
        ("qwen4_qsa_fa_wmma", "gather", &["-DGATHER=1"]),
        ("qwen4_qsa_fa_wmma", "int8", &["-DINT8_QK=1"]),
        ("qwen4_qsa_fa_wmma", "gather_int8", &["-DGATHER=1", "-DINT8_QK=1"]),
        ("pee_attn_d128", "wmma", &["-DRDNA3_WMMA=1"]),
    ] {
        let tmp = format!("{out}/{shader}_combined.comp");
        let ok = Command::new("glslc")
            .arg(format!("-I{}", vk_shaders.display()))
            .args([
                "--target-env=vulkan1.3", "-O",
            ])
            .args(flags)
            .args([
                "-o", &format!("{out}/{shader}_{variant}.spv"),
                &tmp,
            ])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for {shader}_{variant}");
    }
    // Dory 2.0 engine-private kernels (`crates/model/src/dory2_gpu.rs`, GLSL mirror of `dory2.metal`):
    // one SPIR-V blob per compile-time `OP` and per weight format / tile variant.
    println!("cargo:rerun-if-changed={}", vk_shaders.join("dory2.comp").display());
    let dory_src = std::fs::read_to_string(vk_shaders.join("dory2.comp")).expect("dory2.comp");
    let tmp = format!("{out}/dory2_combined.comp");
    std::fs::write(&tmp, &dory_src).expect("write dory2 shader");
    let mut dory_variants: Vec<(String, Vec<String>)> = Vec::new();
    for op in [1, 2, 3, 4, 5, 10, 11, 14] {
        dory_variants.push((format!("op{op}"), vec![format!("-DOP={op}")]));
    }
    for op in [1, 3] {
        dory_variants.push((
            format!("op{op}_snaphist"),
            vec![format!("-DOP={op}"), "-DSNAP_HIST=1".to_string()],
        ));
    }
    for wf in [0, 1, 2] {
        for nr in [1, 2] {
            dory_variants.push((format!("op12_w{wf}_nr{nr}"), vec![format!("-DOP=12"), format!("-DWFMT={wf}"), format!("-DGEMV_NR={nr}")]));
        }
        for t in [0, 1] {
            for bn in [8, 16, 32, 64] {
                dory_variants.push((
                    format!("op13_w{wf}_t{t}_bn{bn}"),
                    vec![format!("-DOP=13"), format!("-DWFMT={wf}"), format!("-DW_TRANS={t}"), format!("-DSPEC_BN={bn}")],
                ));
            }
        }
        dory_variants.push((format!("op15_w{wf}"), vec![format!("-DOP=15"), format!("-DWFMT={wf}")]));
    }
    // OP 13 on GPUs with `GL_KHR_cooperative_matrix`:
    // - RDNA 3 / 3.5 WMMA (`-DDORY2_WMMA=1`): 16x16x16 f16 fragments over 32-lane subgroups
    //   (`W_TRANS=0 && BN=8` compiles the 32-lane streaming K-major batched GEMV, shared by Intel).
    // - Intel Xe2 / Xe3 XMX (`-DDORY2_XMX=1`): 8x16x16 f16 fragments over 16-lane subgroups.
    for wf in [0, 1, 2] {
        for t in [0, 1] {
            for bn in [8, 16, 32, 64] {
                let mut fl = vec![format!("-DOP=13"), format!("-DWFMT={wf}"), format!("-DW_TRANS={t}"), format!("-DSPEC_BN={bn}"), "-DDORY2_WMMA=1".to_string()];
                if t == 0 && bn == 8 { fl.push("-DSPEC_WG=256".to_string()); }
                dory_variants.push((format!("op13_w{wf}_t{t}_bn{bn}_wmma"), fl));
                if !(t == 0 && bn == 8) {
                    dory_variants.push((
                        format!("op13_w{wf}_t{t}_bn{bn}_xmx"),
                        vec![format!("-DOP=13"), format!("-DWFMT={wf}"), format!("-DW_TRANS={t}"), format!("-DSPEC_BN={bn}"), "-DDORY2_XMX=1".to_string()],
                    ));
                }
            }
            for (suf, def) in [("wmma", "-DDORY2_WMMA=1"), ("xmx", "-DDORY2_XMX=1")] {
                dory_variants.push((
                    format!("op13_w{wf}_t{t}_bn128_{suf}"),
                    vec![
                        "-DOP=13".to_string(), format!("-DWFMT={wf}"), format!("-DW_TRANS={t}"),
                        "-DSPEC_BM=64".to_string(), "-DSPEC_BN=128".to_string(), "-DSPEC_WG=256".to_string(),
                        def.to_string(),
                    ],
                ));
            }
            if t == 0 {
                for bn in [8, 16, 32, 64] {
                    let mut fl = vec![
                        "-DOP=13".to_string(), format!("-DWFMT={wf}"), "-DW_TRANS=0".to_string(),
                        format!("-DSPEC_BN={bn}"), "-DSINGLE_MAT=1".to_string(), "-DDORY2_WMMA=1".to_string(),
                    ];
                    if bn == 8 { fl.push("-DSPEC_WG=256".to_string()); }
                    dory_variants.push((format!("op13_w{wf}_t0_bn{bn}_s1_wmma"), fl));
                    if bn != 8 {
                        dory_variants.push((
                            format!("op13_w{wf}_t0_bn{bn}_s1_xmx"),
                            vec![
                                "-DOP=13".to_string(), format!("-DWFMT={wf}"), "-DW_TRANS=0".to_string(),
                                format!("-DSPEC_BN={bn}"), "-DSINGLE_MAT=1".to_string(), "-DDORY2_XMX=1".to_string(),
                            ],
                        ));
                    }
                }
                for (suf, def) in [("wmma", "-DDORY2_WMMA=1"), ("xmx", "-DDORY2_XMX=1")] {
                    dory_variants.push((
                        format!("op13_w{wf}_t0_bn128_s1_{suf}"),
                        vec![
                            "-DOP=13".to_string(), format!("-DWFMT={wf}"), "-DW_TRANS=0".to_string(),
                            "-DSPEC_BM=64".to_string(), "-DSPEC_BN=128".to_string(), "-DSPEC_WG=256".to_string(),
                            "-DSINGLE_MAT=1".to_string(), def.to_string(),
                        ],
                    ));
                }
            }
        }
    }
    for (name, flags) in &dory_variants {
        let ok = Command::new("glslc")
            .arg(format!("-I{}", vk_shaders.display()))
            .args(["--target-env=vulkan1.3", "-O"])
            .args(flags)
            .args(["-o", &format!("{out}/dory2_{name}.spv"), &tmp])
            .status()
            .expect("glslc");
        assert!(ok.success(), "glslc failed for dory2 {name}");
    }
}

#[cfg(target_os = "macos")]
fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let vk_shaders = std::path::Path::new("../vk/shaders").canonicalize().expect("shader dir");
    let metal_dir = std::path::Path::new("../vk/metal_shaders");
    if let Ok(canon_m) = metal_dir.canonicalize() {
        println!("cargo:rerun-if-changed={}", canon_m.display());
    }
    for s in OWNED {
        println!("cargo:rerun-if-changed={}", vk_shaders.join(format!("{s}.comp")).display());
        let mp = metal_dir.join(format!("{s}.metal"));
        if mp.exists() {
            println!("cargo:rerun-if-changed={}", mp.canonicalize().unwrap().display());
        }
    }
    println!("cargo:rerun-if-changed={}", vk_shaders.join("gemv_tables.inc").display());

    let tables = std::fs::read_to_string(vk_shaders.join("gemv_tables.inc"))
        .expect("gemv_tables.inc");

    for shader in OWNED {
        let native_metal = metal_dir.join(format!("{shader}.metal"));
        let out_spv = format!("{out}/{shader}.spv");
        let out_tag = format!("{out}/{shader}.hash");
        let comp_src = std::fs::read_to_string(vk_shaders.join(format!("{shader}.comp")))
            .expect("shader source");
        let combined = comp_src.replace("// TABLES-HERE", &tables);
        let write_sc = |shader: &str, combined: &str, native: bool, out_spv: &str| {
            if !SC_FALLBACK.contains(&shader) {
                return;
            }
            let sc_spv = format!("{out}/{shader}_sc.spv");
            if native {
                let sc_tag = format!("{out}/{shader}_sc.hash");
                let h = format!("glsl:{:016x}:{}", fnv64(combined.as_bytes()), combined.len());
                if std::path::Path::new(&sc_spv).exists()
                    && std::fs::read_to_string(&sc_tag).ok().as_deref() == Some(h.as_str())
                {
                    return;
                }
                let blob = compile_glsl_to_lmtl(shader, combined);
                std::fs::write(&sc_spv, blob).unwrap_or_else(|e| panic!("write {sc_spv}: {e}"));
                let _ = std::fs::write(&sc_tag, h);
            } else {
                std::fs::copy(out_spv, &sc_spv)
                    .unwrap_or_else(|e| panic!("copy {out_spv} -> {sc_spv}: {e}"));
            }
        };
        if native_metal.exists() {
            let msl = std::fs::read_to_string(&native_metal)
                .unwrap_or_else(|e| panic!("read {}: {e}", native_metal.display()));
            let h = format!(
                "native:{:016x}:{}:{:016x}:{}",
                fnv64(msl.as_bytes()),
                msl.len(),
                fnv64(combined.as_bytes()),
                combined.len()
            );
            if std::path::Path::new(&out_spv).exists()
                && std::fs::read_to_string(&out_tag).ok().as_deref() == Some(h.as_str())
            {
                write_sc(shader, &combined, true, &out_spv);
                continue;
            }
            validate_vulkan_glsl(shader, &combined);
            if *shader == "nemotron_h_moe_mm" {
                validate_vulkan_glsl_defines(
                    "nemotron_h_moe_mm_wmma",
                    &combined,
                    &[("RDNA3_WMMA", Some("1"))],
                );
            }
            let blob = pack_native_metal(&msl);
            std::fs::write(&out_spv, blob).unwrap_or_else(|e| panic!("write {shader}.spv: {e}"));
            let _ = std::fs::write(&out_tag, h);
            write_sc(shader, &combined, true, &out_spv);
        } else {
            let h = format!("glsl:{:016x}:{}", fnv64(combined.as_bytes()), combined.len());
            if std::path::Path::new(&out_spv).exists()
                && std::fs::read_to_string(&out_tag).ok().as_deref() == Some(h.as_str())
            {
                write_sc(shader, &combined, false, &out_spv);
                continue;
            }
            validate_vulkan_glsl(shader, &combined);
            if *shader == "nemotron_h_moe_mm" {
                validate_vulkan_glsl_defines(
                    "nemotron_h_moe_mm_wmma",
                    &combined,
                    &[("RDNA3_WMMA", Some("1"))],
                );
            }
            let blob = if combined.contains("GL_KHR_cooperative_matrix") {
                pack_stub_metal()
            } else {
                compile_glsl_to_lmtl(shader, &combined)
            };
            std::fs::write(&out_spv, blob).unwrap_or_else(|e| panic!("write {shader}.spv: {e}"));
            let _ = std::fs::write(&out_tag, h);
            write_sc(shader, &combined, false, &out_spv);
        }
    }
    // Stub AMD RDNA 3.5 Wave32 (`_wmma`) variants referenced by `kernels::qwen4` / `kernels::nemotron_h` (`use_w32` is false on Metal), and the Intel XMX 128-token `gemm_kq_xmx` variant (`pipe_gemm_kq_xmx_t128` returns None without `coop_mat_i8_xmx`).
    for w in ["qwen4_mm_wmma", "qwen4_moe_mm_wmma", "nemotron_h_moe_mm_wmma", "pee_attn_d128_wmma", "gemm_kq_xmx_t128", "gemm_kq_q6k_xmx_t128"] {
        let p = format!("{out}/{w}.spv");
        if !std::path::Path::new(&p).exists() {
            std::fs::write(&p, pack_stub_metal()).unwrap_or_else(|e| panic!("write {w}.spv: {e}"));
        }
    }
    // `pee_attn_d128` has an RDNA (`RDNA3_WMMA`) and a generic GLSL branch; Metal loads the
    // native blob, so parse-check both branches here. The validator has no include handler, so
    // inline `asr_common.glsl` (which has no includes of its own).
    {
        let common = std::fs::read_to_string(vk_shaders.join("asr_common.glsl"))
            .expect("asr_common.glsl");
        let src = std::fs::read_to_string(vk_shaders.join("pee_attn_d128.comp"))
            .expect("pee_attn_d128.comp")
            .replace("#include \"asr_common.glsl\"", &common);
        println!("cargo:rerun-if-changed={}", vk_shaders.join("pee_attn_d128.comp").display());
        validate_vulkan_glsl_defines("pee_attn_d128", &src, &[]);
        validate_vulkan_glsl_defines("pee_attn_d128_wmma", &src, &[("RDNA3_WMMA", Some("1"))]);
    }
    // Native Metal shaders built separately from OWNED, without a Vulkan counterpart in this list.
    for mshader in [
        "qwen4_verify_nax",
        "qwen4_lm_head_nax",
        "qwen4_gdn_nax",
        "qwen4_qsa_nax",
        "qwen4_prefill_nax",
        "qwen4_prefill_int8_nax",
        "attn_nax",
        "qwen4_qsa_fa_nax",
        "qwen4_pf_ops_nax",
        "cohere_asr_ops",
        "nemotron_asr_ops",
        "whisper_ops",
        "nemotron3_diar_ops",
        "nemotron_pee_ops",
        "pee_attn_d128",
    ] {
        let msl_path = metal_dir.join(format!("{mshader}.metal"));
        println!("cargo:rerun-if-changed={}", msl_path.display());
        let msl = std::fs::read_to_string(&msl_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", msl_path.display()));
        let blob = pack_native_metal(&msl);
        std::fs::write(format!("{out}/{mshader}.spv"), blob)
            .unwrap_or_else(|e| panic!("write {mshader}.spv: {e}"));
    }
}

#[cfg(target_os = "macos")]
fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(target_os = "macos")]
fn pack_native_metal(src: &str) -> Vec<u8> {
    let mut slots: Vec<u8> = Vec::new();
    let mut push_slot: u8 = 30;
    let mut flags: u8 = 1;
    for line in src.lines().take(16) {
        if let Some(rest) = line.trim().strip_prefix("// LMTL_SLOTS:") {
            slots = rest
                .split(',')
                .filter_map(|s| s.trim().parse::<u8>().ok())
                .collect();
        } else if let Some(rest) = line.trim().strip_prefix("// LMTL_PUSH:") {
            let t = rest.trim();
            push_slot = if t == "none" { 0xFF } else { t.parse::<u8>().unwrap_or(30) };
        } else if let Some(rest) = line.trim().strip_prefix("// LMTL_FLAGS:") {
            flags = rest.trim().parse::<u8>().unwrap_or(1);
        }
    }
    // Auto-extract `[[buffer(N)]]` (N < 30) as identity slot mapping `0..=max_slot` when `// LMTL_SLOTS:` is omitted!
    if slots.is_empty() {
        let mut max_slot: Option<u8> = None;
        let mut rest = src;
        while let Some(pos) = rest.find("[[buffer(") {
            rest = &rest[pos + 9..];
            if let Some(end) = rest.find(")]]") {
                if let Ok(n) = rest[..end].trim().parse::<u8>() {
                    if n < 30 && n != push_slot {
                        max_slot = Some(max_slot.map_or(n, |m| m.max(n)));
                    }
                }
            }
        }
        if let Some(m) = max_slot {
            slots = (0..=m).collect();
        }
    }
    let mut hdr = vec![0u8; 38];
    hdr[0..4].copy_from_slice(b"LMTL");
    hdr[4] = (slots.len().min(30)) as u8;
    hdr[5] = push_slot;
    hdr[6] = flags;
    for (i, &b) in slots.iter().take(30).enumerate() {
        hdr[8 + i] = b;
    }
    hdr.extend_from_slice(src.as_bytes());
    hdr
}

#[cfg(target_os = "macos")]
fn pack_stub_metal() -> Vec<u8> {
    let stub = "#include <metal_stdlib>\nusing namespace metal;\nkernel void main0() {}\n";
    let mut hdr = vec![0u8; 38];
    hdr[0..4].copy_from_slice(b"LMTL");
    hdr[4] = 0;
    hdr[5] = 0xFF;
    hdr[6] = 1;
    hdr.extend_from_slice(stub.as_bytes());
    hdr
}

#[cfg(target_os = "macos")]
fn preprocess_dp4a_for_msl(src: &str) -> String {
    if !src.contains("dotPacked4x8EXT") && !src.contains("GL_EXT_integer_dot_product") {
        return src.to_string();
    }
    let mut lines_out = Vec::new();
    let mut last_directive_idx = 0usize;
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.contains("GL_EXT_integer_dot_product") {
            continue;
        }
        lines_out.push(line.to_string());
        if trimmed.starts_with("#version") || trimmed.starts_with("#extension") {
            last_directive_idx = lines_out.len();
        }
    }
    let helper = r#"
int lunatic_s8_at(int v, int shift) {
    int b = (v >> shift) & 255;
    return b - ((b & 128) << 1);
}
int lunatic_dp4a(int a, int b) {
    return lunatic_s8_at(a, 0) * lunatic_s8_at(b, 0)
         + lunatic_s8_at(a, 8) * lunatic_s8_at(b, 8)
         + lunatic_s8_at(a, 16) * lunatic_s8_at(b, 16)
         + lunatic_s8_at(a, 24) * lunatic_s8_at(b, 24);
}
"#;
    lines_out.insert(last_directive_idx, helper.to_string());
    lines_out.join("\n").replace("dotPacked4x8EXT", "lunatic_dp4a")
}

#[cfg(target_os = "macos")]
fn validate_vulkan_glsl(name: &str, raw_glsl: &str) {
    validate_vulkan_glsl_defines(name, raw_glsl, &[]);
}

#[cfg(target_os = "macos")]
fn validate_vulkan_glsl_defines(name: &str, raw_glsl: &str, defines: &[(&str, Option<&str>)]) {
    use glslang::{
        Compiler as GlslCompiler, CompilerOptions as GlslOpts, ShaderInput, ShaderMessage,
        ShaderSource, ShaderStage, SpirvVersion, Target, VulkanVersion,
    };
    let compiler = GlslCompiler::acquire().expect("glslang init");
    let source = ShaderSource::from(raw_glsl);
    let g_opts = GlslOpts {
        source_language: glslang::SourceLanguage::GLSL,
        target: Target::Vulkan {
            version: VulkanVersion::Vulkan1_3,
            spirv_version: SpirvVersion::SPIRV1_5,
        },
        version_profile: None,
        messages: ShaderMessage::DEFAULT | ShaderMessage::VULKAN_RULES | ShaderMessage::SPV_RULES,
    };
    let input = ShaderInput::new(&source, ShaderStage::Compute, &g_opts, Some(defines), None)
        .unwrap_or_else(|e| panic!("Vulkan GLSL input failed for {name}.comp: {e:?}"));
    let shader = compiler
        .create_shader(input)
        .unwrap_or_else(|e| panic!("Vulkan GLSL parse failed for {name}.comp: {e}"));
    let _ = shader
        .compile()
        .unwrap_or_else(|e| panic!("Vulkan GLSL SPIR-V compile failed for {name}.comp: {e}"));
}

#[cfg(target_os = "macos")]
fn compile_glsl_to_lmtl(name: &str, raw_glsl: &str) -> Vec<u8> {
    use glslang::{
        Compiler as GlslCompiler, CompilerOptions as GlslOpts, ShaderInput, ShaderMessage,
        ShaderSource, ShaderStage, SpirvVersion, Target, VulkanVersion,
    };
    use spirv_cross2::{
        compile::{
            msl::{BindTarget, MetalPlatform, MslVersion, ResourceBinding},
            CompilableTarget,
        },
        reflect::{DecorationValue, ResourceType},
        spirv, Compiler as SpvCompiler, Module,
    };

    let glsl = preprocess_dp4a_for_msl(raw_glsl);
    let compiler = GlslCompiler::acquire().expect("glslang init");
    let source = ShaderSource::from(glsl.as_str());
    let g_opts = GlslOpts {
        source_language: glslang::SourceLanguage::GLSL,
        target: Target::Vulkan {
            version: VulkanVersion::Vulkan1_3,
            spirv_version: SpirvVersion::SPIRV1_5,
        },
        version_profile: None,
        messages: ShaderMessage::DEFAULT | ShaderMessage::VULKAN_RULES | ShaderMessage::SPV_RULES,
    };
    let defines: &[(&str, Option<&str>)] = &[];
    let input = ShaderInput::new(&source, ShaderStage::Compute, &g_opts, Some(defines), None)
        .unwrap_or_else(|e| panic!("glslang input failed for {name}: {e:?}"));
    let shader = compiler
        .create_shader(input)
        .unwrap_or_else(|e| panic!("glslang parse failed for {name}: {e}"));
    let spv_words = shader
        .compile()
        .unwrap_or_else(|e| panic!("glslang compile failed for {name}: {e}"));

    let module = Module::from_words(&spv_words);
    let mut spvc = SpvCompiler::<spirv_cross2::targets::Msl>::new(module)
        .unwrap_or_else(|e| panic!("spirv-cross init failed for {name}: {e}"));

    let resources = spvc
        .shader_resources()
        .unwrap_or_else(|e| panic!("spirv-cross resources failed for {name}: {e}"));

    let mut ssbos = Vec::new();
    for res in resources
        .resources_for_type(ResourceType::StorageBuffer)
        .unwrap_or_else(|e| panic!("ssbo reflect {name}: {e}"))
    {
        let orig_bind = match spvc.decoration(res.id, spirv::Decoration::Binding).unwrap() {
            Some(DecorationValue::Literal(b)) => b,
            _ => 0,
        };
        ssbos.push((orig_bind, res.id));
    }
    ssbos.sort_by_key(|&(b, id)| (b, id.id()));
    assert!(
        ssbos.len() <= 28,
        "shader {name} has {} SSBO variables (> 28 Metal buffer slots)",
        ssbos.len()
    );

    let mut slot_to_vk = [0u8; 30];
    for (slot_idx, &(orig_bind, var_id)) in ssbos.iter().enumerate() {
        let slot = slot_idx as u32;
        slot_to_vk[slot_idx] = orig_bind as u8;
        spvc.set_decoration(var_id, spirv::Decoration::DescriptorSet, Some(0))
            .unwrap();
        spvc.set_decoration(var_id, spirv::Decoration::Binding, Some(slot))
            .unwrap();
        spvc.add_resource_binding(
            spirv::ExecutionModel::GLCompute,
            ResourceBinding::from_qualified(0, slot),
            &BindTarget {
                buffer: slot,
                texture: 0,
                sampler: 0,
                count: None,
            },
        )
        .unwrap();
    }

    let has_push = resources
        .resources_for_type(ResourceType::PushConstant)
        .unwrap()
        .next()
        .is_some();
    let push_slot: u8 = if has_push {
        spvc.add_resource_binding(
            spirv::ExecutionModel::GLCompute,
            ResourceBinding::PushConstantBuffer,
            &BindTarget {
                buffer: 30,
                texture: 0,
                sampler: 0,
                count: None,
            },
        )
        .unwrap();
        30
    } else {
        0xFF
    };

    let mut msl_opts = spirv_cross2::targets::Msl::options();
    msl_opts.version = MslVersion::from((3, 1));
    msl_opts.platform = MetalPlatform::MacOS;
    msl_opts.swizzle_buffer_index = 29;
    msl_opts.buffer_size_buffer_index = 28;

    let artifact = spvc
        .compile(&msl_opts)
        .unwrap_or_else(|e| panic!("spirv-cross MSL compile failed for {name}: {e}"));
    let msl_src = artifact.to_string();

    let mut hdr = vec![0u8; 38];
    hdr[0..4].copy_from_slice(b"LMTL");
    hdr[4] = ssbos.len() as u8;
    hdr[5] = push_slot;
    hdr[6] = 0;
    hdr[8..38].copy_from_slice(&slot_to_vk);
    hdr.extend_from_slice(msl_src.as_bytes());
    hdr
}
