//! Benchmark, parity, and DFlash-2 speculative decoding harness for Meta Muse Glimmer 1.5 (`muse-glimmer`) on CUDA.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("perf_glimmer_cuda requires the `cuda` feature");
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    lunatic_local::glimmer_bench_cuda::run()
}
