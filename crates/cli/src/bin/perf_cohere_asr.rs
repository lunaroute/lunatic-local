//! Cohere Transcribe 2.0 Nano / Full benchmark.
fn main() -> anyhow::Result<()> {
    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    return lunatic_local::asr::benchmark(true);
    #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
    anyhow::bail!("perf_cohere_asr requires CUDA, Vulkan or Metal")
}
