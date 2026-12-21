//! Cohere Transcribe 2.0 Nano / Full benchmark.
fn main() -> anyhow::Result<()> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
    return lunatic_local::asr::benchmark(true);
    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "cpu")))]
    anyhow::bail!("perf_cohere_asr requires CPU (--features cpu), CUDA, Vulkan or Metal")
}
