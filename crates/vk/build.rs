#[cfg(not(target_os = "macos"))]
fn main() {
    use std::process::Command;
    println!("cargo:rerun-if-changed=shaders");
    let out_dir = std::env::var("OUT_DIR").unwrap();
    for entry in std::fs::read_dir("shaders").expect("shaders dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("comp") {
            continue;
        }
        let stem_s = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if stem_s.starts_with("gemv")
            || stem_s.starts_with("gemm")
            || stem_s == "elementwise"
            || stem_s == "deltarule"
            || stem_s == "attn"
            || stem_s.starts_with("tts_")
            // Compiled per `#define OP` by `crates/kernels/build.rs`.
            || stem_s == "dory2"
        {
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
    }
}

#[cfg(target_os = "macos")]
fn main() {
    println!("cargo:rerun-if-changed=objc/metal_rt.h");
    println!("cargo:rerun-if-changed=objc/metal_rt.mm");

    cc::Build::new()
        .cpp(true)
        .file("objc/metal_rt.mm")
        .flag("-fobjc-arc")
        .flag("-std=c++20")
        .flag("-O3")
        .flag("-Wno-unguarded-availability-new")
        .compile("lunatic_metal_rt");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    for stem in ["bw_read", "flag"] {
        let msl_path = std::path::Path::new("metal_shaders").join(format!("{stem}.metal"));
        println!("cargo:rerun-if-changed={}", msl_path.display());
        let src = std::fs::read_to_string(&msl_path).expect("read metal shader");
        let blob = pack_native_metal(&src);
        std::fs::write(format!("{out_dir}/{stem}.spv"), blob).expect("write LMTL blob");
    }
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
