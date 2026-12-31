use std::path::Path;

/// Support both the flat fixture layout and the CLI's model-per-directory layout.
pub fn qwen38_27b() -> &'static Path {
    let flat = Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if flat.is_file() {
        flat
    } else {
        Path::new("../../models/Qwen3.8-27B/Qwen3.8-27B-UD-IQ4_XS.gguf")
    }
}

/// `weight_image::kv_bytes` must grow with the context by most of what the engine really allocates,
/// and never by more. `build` makes the engine for a context length.
#[cfg(feature = "vulkan")]
#[allow(dead_code)]
pub fn assert_kv_estimate(name: &str, g: &gguf::Gguf, gpu: &vk::Gpu, build: impl FnMut(u32)) {
    let kv = |ctx: u32| model::weight_image::kv_bytes(g, ctx, 1).unwrap_or_else(|| panic!("{name}: no KV estimate"));
    assert_kv_growth(name, gpu, build, kv);
    assert_eq!(model::weight_image::kv_bytes(g, 16_384, 3), Some(3 * kv(16_384)), "{name}: slots");
}

#[cfg(feature = "vulkan")]
#[allow(dead_code)]
pub fn assert_kv_growth(name: &str, gpu: &vk::Gpu, mut build: impl FnMut(u32), kv: impl Fn(u32) -> u64) {
    let mut allocated = |ctx: u32| {
        let before = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
        build(ctx);
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) - before
    };
    let _warm = allocated(16_384); // shared weight windows are counted once
    let real = allocated(32_768) - allocated(16_384);
    let estimate = kv(32_768) - kv(16_384);
    eprintln!("{name}: estimated {estimate} B, allocated {real} B");
    assert!(estimate <= real && estimate * 3 >= real * 2, "{name}: estimated {estimate} B, allocated {real} B");
}

/// Run one test of this binary again in its own process, with the shaders and command queue macOS 15 has.
#[cfg(target_os = "macos")]
#[allow(dead_code)]
pub fn rerun_as_macos_15(test: &str) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .envs([("LUNATIC_MSL3", "1"), ("LUNATIC_METAL4", "0")])
        .output()
        .unwrap();
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && stdout.contains("1 passed"), "{test}:\n{stdout}{stderr}");
}
