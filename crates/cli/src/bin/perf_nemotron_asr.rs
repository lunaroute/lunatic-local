//! Native CUDA (`sm_86` RTX 3090 + `sm_120a`) and Apple Silicon Metal 4 benchmark & transcription
//! runner for NVIDIA Nemotron 3.5 ASR Streaming 0.6B.

#[cfg(not(any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))))]
fn main() {
    eprintln!("perf_nemotron_asr requires --features cuda (NVIDIA GPU) or Apple Silicon Metal (macOS)");
    std::process::exit(1);
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use model::cohere_asr::WeightFmt;
    use model::cohere_audio::load_wav_16k_mono;
    use std::path::PathBuf;

    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
    };
    let flag_u = |k: &str, def: usize| -> usize {
        flag_s(k).and_then(|v| v.parse().ok()).unwrap_or(def)
    };
    let has = |k: &str| args.iter().any(|a| a == k);

    if has("--help") || has("-h") || args.len() < 2 {
        println!(
            "Usage: perf_nemotron_asr --model <DIR> --wav <FILE> [--lang en|de|fr|auto] [--quant f16|bf16|q8_0|q5_0|q4_1|q4_0] [--runs N] [--warmup N] [--device N]"
        );
        return Ok(());
    }

    let model_dir = PathBuf::from(flag_s("--model").context("--model <DIR> required")?);
    let wav_list_path = flag_s("--wav-list");
    let wav_path = if wav_list_path.is_none() {
        Some(PathBuf::from(flag_s("--wav").context("--wav <FILE> or --wav-list <TSV> required")?))
    } else {
        None
    };
    let lang = flag_s("--lang");
    let quant_s = flag_s("--quant").unwrap_or_else(|| "q4_1".into());
    let enc_fmt = WeightFmt::from_str(&quant_s)?;
    let runs = flag_u("--runs", 5).max(1);
    let warmup = flag_u("--warmup", 1);

    if let Some(list_p) = wav_list_path {
        let lines = std::fs::read_to_string(&list_p).with_context(|| format!("read {list_p}"))?;
        #[cfg(feature = "cuda")]
        let mut engine = cuda::NemotronAsrCuda::load(&model_dir, enc_fmt, flag_s("--device").and_then(|s| s.parse().ok()))?;
        #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
        let gpu = vk::Gpu::new()?;
        #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
        let mut engine = model::nemotron_asr_gpu::NemotronAsrGpu::load(&gpu, &model_dir, enc_fmt)?;
        for line in lines.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            let mut it = line.split('\t');
            let id = it.next().unwrap_or("");
            let lg = it.next().unwrap_or("en");
            let wp = it.next().unwrap_or("");
            let (pcm, _) = load_wav_16k_mono(std::path::Path::new(wp))?;
            #[cfg(feature = "cuda")]
            let (text, tm) = engine.transcribe(&pcm, Some(lg))?;
            #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
            let (text, tm) = engine.transcribe(&gpu, &pcm, Some(lg))?;
            println!("{id}\t{:.2}\t{text}", tm.total_ms);
        }
        return Ok(());
    }
    let wav_path = wav_path.unwrap();

    let (pcm, dur_s) = load_wav_16k_mono(&wav_path)?;
    if pcm.is_empty() {
        bail!("empty audio file {}", wav_path.display());
    }

    #[cfg(feature = "cuda")]
    let (timings, last_text) = {
        let device_ord = flag_s("--device").and_then(|s| s.parse::<usize>().ok());
        let mut engine = cuda::NemotronAsrCuda::load(&model_dir, enc_fmt, device_ord)?;
        for _ in 0..warmup {
            let _ = engine.transcribe(&pcm, lang.as_deref())?;
        }
        let mut timings = Vec::with_capacity(runs);
        let mut last_text = String::new();
        for _ in 0..runs {
            let (text, tm) = engine.transcribe(&pcm, lang.as_deref())?;
            last_text = text;
            timings.push(tm);
        }
        (timings, last_text)
    };

    #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
    let (timings, last_text) = {
        let gpu = vk::Gpu::new()?;
        let mut engine = model::nemotron_asr_gpu::NemotronAsrGpu::load(&gpu, &model_dir, enc_fmt)?;
        for _ in 0..warmup {
            let _ = engine.transcribe(&gpu, &pcm, lang.as_deref())?;
        }
        let mut timings = Vec::with_capacity(runs);
        let mut last_text = String::new();
        for _ in 0..runs {
            let (text, tm) = engine.transcribe(&gpu, &pcm, lang.as_deref())?;
            last_text = text;
            timings.push(tm);
        }
        (timings, last_text)
    };

    let mut timings = timings;
    timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med = &timings[timings.len() / 2];

    println!("audio: {:.2}s ({} samples @ 16kHz)", dur_s, pcm.len());
    println!(
        "median ({} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks)",
        runs, med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens
    );
    println!("transcript: {last_text}");
    Ok(())
}
