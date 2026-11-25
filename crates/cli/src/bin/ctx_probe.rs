//! ctx ceiling probe: construct the full graph at --ctx N, report the
//! bytes we own, generate at the far end of the context.
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let ctx: u32 = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(512);
    let model = Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let g = Gguf::open(model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;
    let t0 = std::time::Instant::now();
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
    let ours = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    println!("ctx {ctx}: graph built in {:.1}s, allocations {ours:.2} GB", t0.elapsed().as_secs_f64());
    // fill most of the context, then generate across the far end
    let fill: Vec<u32> = std::iter::repeat(1983u32).take((ctx - 16) as usize).collect();
    let t1 = std::time::Instant::now();
    let (out, .., gen_secs) = graph.mtp_generate(&gpu, &g, &fill, 24)?;
    let dt = t1.elapsed().as_secs_f64();
    let gen_only = out.len() as f64 / gen_secs.max(1e-9);
    println!(
        "ctx {ctx}: prefill {} tok in {:.1}s ({:.0} t/s), gen {gen_only:.2} tok/s at pos~{ctx}",
        fill.len(),
        dt - gen_secs,
        fill.len() as f64 / (dt - gen_secs).max(1e-9)
    );
    Ok(())
}
