//! Nemotron 3.5 ASR Streaming 0.6B benchmark.
fn main() -> anyhow::Result<()> {
    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    return lunatic_local::asr::benchmark(false);
    #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
    anyhow::bail!("perf_nemotron_asr requires CUDA, Vulkan or Metal")
}
