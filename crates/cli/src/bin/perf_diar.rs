//! Benchmark, profile and reference-parity check for Nemotron-3-Diarization on Apple Silicon Metal and NVIDIA CUDA.

#[cfg(not(any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))))]
fn main() {
    eprintln!("perf_diar needs Apple Silicon Metal or NVIDIA CUDA");
    std::process::exit(2);
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("perf_diar: {e:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Peak resident set size of this process in bytes (`ru_maxrss` is bytes on macOS, KiB on Linux).
#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn peak_rss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    #[cfg(target_os = "macos")]
    {
        ru.ru_maxrss as u64
    }
    #[cfg(not(target_os = "macos"))]
    {
        (ru.ru_maxrss as u64) * 1024
    }
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
enum PerfEngine {
    #[cfg(feature = "cuda")]
    Cuda(cuda::Nemotron3DiarCuda),
    #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
    Metal(model::nemotron3_diar_gpu::Nemotron3DiarGpu, vk::Gpu),
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
impl PerfEngine {
    fn load(dir: &std::path::Path, device: Option<usize>) -> anyhow::Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let ord = match device {
                Some(d) => Some(d),
                None if std::env::var_os("LUNATIC_CUDA_DEVICE").is_some() => None,
                None => {
                    let n = cuda::runtime::Device::count().unwrap_or(0);
                    (0..n).find(|&i| {
                        cuda::runtime::Device::get(i)
                            .and_then(|d| d.compute_capability())
                            .is_ok_and(|cc| matches!(cc, (12, 0 | 1) | (8, 6)))
                    })
                }
            };
            Ok(Self::Cuda(cuda::Nemotron3DiarCuda::load(dir, ord)?))
        }
        #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
        {
            if let Some(d) = device.filter(|&d| d != 0) {
                anyhow::bail!("device {d} not found: Metal exposes one device (0)");
            }
            let gpu = vk::Gpu::new()?;
            let eng = model::nemotron3_diar_gpu::Nemotron3DiarGpu::load(&gpu, dir)?;
            Ok(Self::Metal(eng, gpu))
        }
    }

    fn max_step_frames(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.config().max_step_frames(),
            #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
            Self::Metal(e, _) => e.config().max_step_frames(),
        }
    }

    fn diarize(
        &mut self,
        pcm: &[f32],
        opts: &model::nemotron3_diar::post::DiarOptions,
    ) -> anyhow::Result<model::nemotron3_diar::post::DiarResult> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.diarize(pcm, opts),
            #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
            Self::Metal(e, gpu) => e.diarize(gpu, pcm, opts),
        }
    }

    fn profile_step(&mut self, l: usize) -> anyhow::Result<model::nemotron3_diar::StepProfile> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.profile_step(l),
            #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
            Self::Metal(e, gpu) => e.profile_step(gpu, l),
        }
    }

    fn gpu_mem(&self) -> (u64, u64) {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => (e.gpu_mem_bytes, e.gpu_mem_bytes),
            #[cfg(all(feature = "vulkan", target_os = "macos", not(feature = "cuda")))]
            Self::Metal(e, gpu) => (gpu.allocated.load(std::sync::atomic::Ordering::Relaxed), e.gpu_mem_bytes),
        }
    }
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn run() -> anyhow::Result<i32> {
    use anyhow::Context;
    use model::cohere_audio::load_wav_16k_mono;
    use model::nemotron3_diar::parity::{frame_agreement, max_abs_diff};
    use model::nemotron3_diar::post::{DiarOptions, DiarTiming};
    use model::nemotron3_diar::refdata::RefDir;
    use std::path::PathBuf;

    /// Spec bounds: probabilities within 0.02 on clips up to 27.2 s, 98% frame agreement on longer ones.
    const MAX_ABS_BOUND: f32 = 0.02;
    const AGREE_BOUND: f64 = 0.98;
    const SHORT_CLIP_ROWS: usize = 2720;

    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let flag_u = |k: &str, def: usize| flag_s(k).and_then(|v| v.parse().ok()).unwrap_or(def);
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") || has("-h") || args.len() < 2 {
        println!(
            "Usage: perf_diar --model <DIAR_DIR> --wav <FILE> [--device N] [--runs 3] [--warmup 1] [--profile] [--parity <REF_CLIP_DIR>] [--json]"
        );
        return Ok(0);
    }
    let model_dir = PathBuf::from(flag_s("--model").context("--model <DIAR_DIR> required")?);
    let wav = PathBuf::from(flag_s("--wav").context("--wav <FILE> required")?);
    let device = lunatic_local::diar::parse_diar_device(flag_s("--device").as_deref())
        .map_err(anyhow::Error::msg)?;
    let (runs, warmup) = (flag_u("--runs", 3).max(1), flag_u("--warmup", 1));
    let (profile, json) = (has("--profile"), has("--json"));
    let parity_dir = flag_s("--parity").map(PathBuf::from);

    let stage = |name: &str| eprintln!("peak RSS after {name}: {:.1} MB", peak_rss_bytes() as f64 / 1e6);
    // Load before decoding, as `lunatic-local diarize` does, so the checkpoint's mapped pages never
    // overlap the whole-file PCM.
    let t = std::time::Instant::now();
    let mut eng = PerfEngine::load(&model_dir, device)?;
    let load_s = t.elapsed().as_secs_f64();
    stage("load");
    let (pcm, dur_s) = load_wav_16k_mono(&wav)?;
    anyhow::ensure!(!pcm.is_empty(), "empty audio file {}", wav.display());
    stage("decode");
    let opts = DiarOptions::default();
    for _ in 0..warmup {
        eng.diarize(&pcm, &opts)?;
    }
    if warmup > 0 {
        stage("warmup");
    }
    let mut timings: Vec<DiarTiming> = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
        let r = eng.diarize(&pcm, &opts)?;
        timings.push(r.timing.clone());
        last = Some(r);
    }
    stage("runs");
    let last = last.expect("runs >= 1");
    let med = |f: fn(&DiarTiming) -> f64| median(timings.iter().map(f).collect());
    let (mel, embed, steps, cache, total) =
        (med(|t| t.mel_ms), med(|t| t.embed_ms), med(|t| t.steps_ms), med(|t| t.cache_ms), med(|t| t.total_ms));
    let n_steps = timings[0].n_steps;
    let rtfx = if total > 0.0 { dur_s / (total / 1000.0) } else { 0.0 };
    let (gpu_alloc, gpu_resident) = eng.gpu_mem();
    let rss = peak_rss_bytes();

    let mut parity_line = None;
    let mut code = 0;
    if let Some(dir) = &parity_dir {
        let r = RefDir::open(dir)?;
        let (flat, shape) = r.f32("probs")?;
        anyhow::ensure!(shape.len() == 2 && shape[1] == 8, "reference probs shape {shape:?}");
        let n = last.probs.len();
        anyhow::ensure!(
            shape[0] > n,
            "reference has {} rows, the port returned {n} (the reference keeps n+1): wrong reference for this audio",
            shape[0]
        );
        let reference: Vec<[f32; 8]> = flat.chunks_exact(8).take(n).map(|c| c.try_into().unwrap()).collect();
        anyhow::ensure!(
            shape[0] == n + 1,
            "reference has {} rows, expected {} (port rows + 1): wrong reference for this audio",
            shape[0],
            n + 1
        );
        if n <= SHORT_CLIP_ROWS {
            let d = max_abs_diff(&reference, &last.probs)?;
            let ok = d <= MAX_ABS_BOUND;
            parity_line = Some(format!("parity max_abs_diff {d:.5} (bound {MAX_ABS_BOUND}) {}", if ok { "PASS" } else { "FAIL" }));
            if !ok {
                code = 1;
            }
        } else {
            let (a, map) = frame_agreement(&reference, &last.probs, 0.5)?;
            let ok = a >= AGREE_BOUND;
            parity_line = Some(format!(
                "parity frame_agreement {a:.5} (bound {AGREE_BOUND}) slot map {map:?} {}",
                if ok { "PASS" } else { "FAIL" }
            ));
            if !ok {
                code = 1;
            }
        }
    }

    let prof = if profile { Some(eng.profile_step(eng.max_step_frames())?) } else { None };

    if json {
        let mut v = serde_json::json!({
            "audio_s": dur_s, "runs": runs, "warmup": warmup, "load_s": load_s,
            "median_ms": {"mel": mel, "embed": embed, "steps": steps, "cache": cache, "total": total},
            "rtfx": rtfx, "n_steps": n_steps, "n_speakers": last.n_speakers, "n_segments": last.segments.len(),
            "gpu_bytes_allocated": gpu_alloc, "gpu_bytes_resident": gpu_resident, "peak_rss_bytes": rss,
        });
        if let Some(l) = &parity_line {
            v["parity"] = serde_json::json!(l);
        }
        if let Some(p) = &prof {
            v["profile"] = serde_json::json!({
                "l": p.l, "step_ms": p.step_ms, "baseline_ms": p.baseline_ms,
                "kinds": p.kinds.iter().map(|(k, ms)| serde_json::json!({"kind": k, "ms": ms})).collect::<Vec<_>>(),
            });
        }
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        println!("audio {dur_s:.1} s ({:.2} min), load {load_s:.2} s, {runs} runs after {warmup} warmup", dur_s / 60.0);
        println!("median ms: mel {mel:.1}  embed {embed:.1}  steps {steps:.1}  cache {cache:.1}  total {total:.1}");
        println!("RTFx {rtfx:.1}  steps {n_steps}  speakers {}  segments {}", last.n_speakers, last.segments.len());
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        println!(
            "peak GPU bytes {gpu_alloc} ({:.3} GiB); engine resident {gpu_resident} ({:.3} GiB)",
            gib(gpu_alloc),
            gib(gpu_resident)
        );
        println!("peak RSS {rss} bytes ({:.3} GiB)", gib(rss));
        if let Some(l) = &parity_line {
            println!("{l}");
        }
        if let Some(p) = &prof {
            println!("profile_step({}) whole step {:.3} ms, submit baseline {:.3} ms", p.l, p.step_ms, p.baseline_ms);
            let mut kinds = p.kinds.clone();
            kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut sum = 0.0;
            for (k, ms) in &kinds {
                sum += ms;
                println!("  {k:<28} {ms:>9.3} ms  {:>5.1}%", 100.0 * ms / p.step_ms);
            }
            println!("  {:<28} {sum:>9.3} ms  {:>5.1}%", "sum of kinds", 100.0 * sum / p.step_ms);
        }
    }
    Ok(code)
}

#[cfg(all(test, any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))))]
mod tests {
    use super::peak_rss_bytes;

    #[test]
    fn peak_rss_bytes_is_nonzero_and_plausible() {
        // Catches missing KiB -> bytes (* 1024) scaling on Linux where ru_maxrss is in KiB.
        assert!(peak_rss_bytes() >= 1_000_000, "peak_rss_bytes={}", peak_rss_bytes());
    }
}
