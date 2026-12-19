//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) benchmark & transcription runner for
//! **NVIDIA Nemotron 3.5 Transcribe 30B-A4B** (`nemotron_h_moe` + Parallel Expert Encoder `pee`).

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("perf_nemotron_transcribe requires --features cuda (NVIDIA GPU)");
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use model::cohere_asr::WeightFmt;
    use model::cohere_audio::load_wav_16k_mono;
    use std::path::PathBuf;

    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let flag_u = |k: &str, def: usize| flag_s(k).and_then(|v| v.parse().ok()).unwrap_or(def);
    let has = |k: &str| args.iter().any(|a| a == k);

    if has("--help") || has("-h") || args.len() < 2 {
        println!(
            "Usage: perf_nemotron_transcribe --model <DIR_OR_GGUF> (--wav <FILE> | --wav-list <TSV>) [--lang en|de|fr|...] [--task transcribe|translate] [--prompt <TEXT>] [--quant f16|q8_0|q4_1] [--runs N] [--warmup N] [--max-tokens N] [--device N]"
        );
        return Ok(());
    }

    let model_path = PathBuf::from(flag_s("--model").context("--model <DIR_OR_GGUF> required")?);
    let wav_list_path = flag_s("--wav-list");
    let wav_path = if wav_list_path.is_none() {
        Some(PathBuf::from(flag_s("--wav").context("--wav <FILE> or --wav-list <TSV> required")?))
    } else {
        None
    };
    let lang = flag_s("--lang");
    let task = flag_s("--task").unwrap_or_else(|| "transcribe".into());
    let prompt = flag_s("--prompt");
    let enc_fmt = WeightFmt::from_str(&flag_s("--quant").unwrap_or_else(|| "f16".into()))?;
    let runs = flag_u("--runs", 3).max(1);
    let warmup = flag_u("--warmup", 1);
    let max_tokens = flag_u("--max-tokens", 512);
    let device_ord = flag_s("--device").and_then(|s| s.parse::<usize>().ok());

    let mut engine = cuda::Nemotron35TranscribeCuda::load(&model_path, enc_fmt, device_ord)?;

    if let Some(list_p) = wav_list_path {
        let lines = std::fs::read_to_string(&list_p).with_context(|| format!("read {list_p}"))?;
        for line in lines.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            let mut it = line.split('\t');
            let id = it.next().unwrap_or("");
            let lg = it.next().unwrap_or("en");
            let wp = it.next().unwrap_or("");
            let (pcm, _) = load_wav_16k_mono(std::path::Path::new(wp))?;
            let (text, tm) = engine.transcribe(&pcm, Some(lg), &task, prompt.as_deref(), max_tokens)?;
            println!("{id}\t{:.2}\t{text}", tm.total_ms);
        }
        return Ok(());
    }

    let wav_path = wav_path.unwrap();
    let (pcm, dur_s) = load_wav_16k_mono(&wav_path)?;
    if pcm.is_empty() {
        bail!("empty audio file {}", wav_path.display());
    }

    for _ in 0..warmup {
        let _ = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
    }
    let mut timings = Vec::with_capacity(runs);
    let mut last_text = String::new();
    for _ in 0..runs {
        let (text, tm) = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
        last_text = text;
        timings.push(tm);
    }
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
