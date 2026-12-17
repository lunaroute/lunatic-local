//! Native CUDA (`sm_86` RTX 3090 + `sm_120a`) and Apple Silicon Metal 4 benchmark & transcription
//! runner for Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B).

#[cfg(not(any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))))]
fn main() {
    eprintln!("perf_cohere_asr requires --features cuda (NVIDIA GPU) or Apple Silicon Metal (macOS)");
    std::process::exit(1);
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use model::cohere_asr::CohereQuant;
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
            "Usage: perf_cohere_asr --model <DIR> --wav <FILE> [--lang en|de|fr|auto] [--mode verbatim|clean] [--quant bf16|f16|q8_0|q5_0|q4_1|q4_0|hybrid|hybrid_q4|q8_q4_1|<enc>:<dec>] [--runs N] [--warmup N] [--max-tokens N] [--device N]"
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
    let mode = flag_s("--mode").unwrap_or_else(|| "verbatim".into());
    let quant_s = flag_s("--quant").unwrap_or_else(|| "hybrid".into());
    let quant = CohereQuant::from_str(&quant_s)?;
    let runs = flag_u("--runs", 3).max(1);
    let warmup = flag_u("--warmup", 1);
    let max_tokens = flag_u("--max-tokens", 448);

    if let Some(list_p) = wav_list_path {
        let lines = std::fs::read_to_string(&list_p).with_context(|| format!("read {list_p}"))?;
        #[cfg(feature = "cuda")]
        let mut engine = cuda::CohereAsrCuda::load(&model_dir, quant, flag_s("--device").and_then(|s| s.parse().ok()))?;
        #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
        let gpu = vk::Gpu::new()?;
        #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
        let mut engine = model::cohere_asr_gpu::CohereAsrGpu::load(&gpu, &model_dir, quant)?;
        for line in lines.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            let mut it = line.split('\t');
            let id = it.next().unwrap_or("");
            let lg = it.next().unwrap_or("en");
            let wp = it.next().unwrap_or("");
            let (pcm, _) = load_wav_16k_mono(std::path::Path::new(wp))?;
            #[cfg(feature = "cuda")]
            let (text, tm) = engine.transcribe(&pcm, Some(lg), &mode, true, max_tokens)?;
            #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
            let (text, tm) = engine.transcribe(&gpu, &pcm, Some(lg), &mode, true, max_tokens)?;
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
        let mut engine = cuda::CohereAsrCuda::load(&model_dir, quant, device_ord)?;
        for _ in 0..warmup {
            let _ = engine.transcribe(&pcm, lang.as_deref(), &mode, true, max_tokens)?;
        }
        let mut timings = Vec::with_capacity(runs);
        let mut last_text = String::new();
        for _ in 0..runs {
            let (text, tm) = engine.transcribe(&pcm, lang.as_deref(), &mode, true, max_tokens)?;
            last_text = text;
            timings.push(tm);
        }
        (timings, last_text)
    };

    #[cfg(all(not(feature = "cuda"), feature = "vulkan", target_os = "macos"))]
    let (timings, last_text) = {
        let gpu = vk::Gpu::new()?;
        let mut engine = model::cohere_asr_gpu::CohereAsrGpu::load(&gpu, &model_dir, quant)?;
        for _ in 0..warmup {
            let _ = engine.transcribe(&gpu, &pcm, lang.as_deref(), &mode, true, max_tokens)?;
        }
        let mut timings = Vec::with_capacity(runs);
        let mut last_text = String::new();
        for _ in 0..runs {
            let (text, tm) = engine.transcribe(&gpu, &pcm, lang.as_deref(), &mode, true, max_tokens)?;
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
        "median ({} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks, {:.1} tok/s)",
        runs, med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens, med.dec_tok_s()
    );
    println!("transcript: {last_text}");
    Ok(())
}
