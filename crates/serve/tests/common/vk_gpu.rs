#[cfg(feature = "vulkan")]
pub fn try_vk_gpu() -> Option<vk::Gpu> {
    let force_no_gpu = std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some();
    let require_gpu = matches!(std::env::var("LUNATIC_REQUIRE_GPU").as_deref(), Ok("1" | "true" | "TRUE"));
    assert!(
        !(force_no_gpu && require_gpu),
        "LUNATIC_FORCE_NO_GPU conflicts with LUNATIC_REQUIRE_GPU=1"
    );
    if force_no_gpu {
        return None;
    }
    match vk::Gpu::new() {
        Ok(gpu) => Some(gpu),
        Err(err) if require_gpu => panic!("LUNATIC_REQUIRE_GPU=1 but Vulkan/Metal initialization failed: {err}"),
        Err(_) => None,
    }
}
