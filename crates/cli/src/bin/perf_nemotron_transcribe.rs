//! Benchmark & transcription runner for **NVIDIA Nemotron 3.5 Transcribe 30B-A4B**
//! (`nemotron_h_moe` + Parallel Expert Encoder `pee`) on zero-`cuBLAS` CUDA (`sm_86` RTX 3090 +
//! `sm_120a`), Apple Silicon Metal, and Linux Vulkan AMD RDNA 3/3.5 Wave32 WMMA.

#[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use model::cohere_asr::WeightFmt;
    use model::cohere_audio::load_wav_16k_mono;
    use model::nemotron_transcribe_gpu::NemotronTranscribeGpu;
    use std::path::PathBuf;

    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let flag_u = |k: &str, def: usize| flag_s(k).and_then(|v| v.parse().ok()).unwrap_or(def);
    let has = |k: &str| args.iter().any(|a| a == k);

    if has("--help") || has("-h") || args.len() < 2 {
        println!(
            "Usage: perf_nemotron_transcribe --model <DIR_OR_GGUF> (--wav <FILE> | --wav-list <TSV>) [--lang en|de|fr|...] [--task transcribe|translate] [--prompt <TEXT>] [--quant f16] [--runs N] [--warmup N] [--max-tokens N] [--device N]"
        );
        println!(
            "{} backend; --dflash/--parity are CUDA-only.",
            if cfg!(target_os = "macos") { "Apple Silicon Metal" } else { "Linux Vulkan (AMD RDNA 3/3.5 Wave32 WMMA)" }
        );
        return Ok(());
    }
    if has("--dflash") || has("--parity") {
        bail!("--dflash/--parity are CUDA-only on this build");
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
    if let Some(d) = device_ord {
        if d != 0 {
            bail!(
                "device {d} not found: {} backend supports device 0",
                if cfg!(target_os = "macos") { "Metal" } else { "Vulkan" }
            );
        }
    }

    let gpu = vk::Gpu::new()?;
    let mut engine = NemotronTranscribeGpu::load(&gpu, &model_path, enc_fmt)?;

    if let Some(list_p) = wav_list_path {
        let lines = std::fs::read_to_string(&list_p).with_context(|| format!("read {list_p}"))?;
        for line in lines.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split('\t');
            let id = it.next().unwrap_or("");
            let lg = it.next().unwrap_or("en");
            let wp = it.next().unwrap_or("");
            let (pcm, _) = load_wav_16k_mono(std::path::Path::new(wp))?;
            let (text, tm) = engine.transcribe(&gpu, &pcm, Some(lg), &task, prompt.as_deref(), max_tokens)?;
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
        let _ = engine.transcribe(&gpu, &pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
    }
    let mut timings = Vec::with_capacity(runs);
    let mut last_text = String::new();
    for _ in 0..runs {
        let (text, tm) = engine.transcribe(&gpu, &pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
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
    let (mtp_acc, mtp_draft) = engine.last_mtp_stats();
    if mtp_draft > 0 {
        println!(
            "mtp: accepted {mtp_acc}/{mtp_draft} ({:.1}%)",
            100.0 * mtp_acc as f64 / mtp_draft as f64
        );
    }
    println!("transcript: {last_text}");
    Ok(())
}

#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
fn main() {
    eprintln!("perf_nemotron_transcribe requires --features cuda (NVIDIA GPU), --features metal (Apple Silicon), or --features vulkan (Linux AMD RDNA)");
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
            "Usage: perf_nemotron_transcribe --model <DIR_OR_GGUF> (--wav <FILE> | --wav-list <TSV>) [--dflash <GGUF>] [--parity] [--lang en|de|fr|...] [--task transcribe|translate] [--prompt <TEXT>] [--quant f16|q8_0|q4_1] [--runs N] [--warmup N] [--max-tokens N] [--device N]"
        );
        return Ok(());
    }

    let model_path = PathBuf::from(flag_s("--model").context("--model <DIR_OR_GGUF> required")?);
    let dflash_path = flag_s("--dflash").map(PathBuf::from);
    let do_parity = has("--parity");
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
    if let Some(ref dp) = dflash_path {
        if !do_parity {
            engine.attach_dflash(dp)?;
        }
    }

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

    if do_parity {
        if let Some(ref dp) = dflash_path {
            let (plain_txt, plain_tm) = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
            println!(
                "[plain] total={:.2} ms (RTFx={:.1}x) | dec={:.2} ms ({} toks, {:.1} tok/s) | text={:?}",
                plain_tm.total_ms, plain_tm.rtfx(), plain_tm.dec_ms, plain_tm.n_tokens, plain_tm.dec_tok_s(), plain_txt
            );
            engine.attach_dflash(dp)?;
            for _ in 0..warmup {
                let _ = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
            }
            let mut dtimings = Vec::with_capacity(runs);
            let mut dtxt = String::new();
            let mut dspec = None;
            for _ in 0..runs {
                let (t, tm) = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
                dtxt = t;
                dtimings.push(tm);
                dspec = engine.last_spec_stats.clone();
            }
            dtimings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let med = &dtimings[dtimings.len() / 2];
            let exact = dtxt == plain_txt;
            let spec_str = dspec.map(|s| {
                let atr = if s.rounds > 0 { (s.accepted + s.rounds) as f64 / s.rounds as f64 } else { 1.0 };
                format!(
                    " | acc={}/{} ({:.1}%, {atr:.2} tok/rnd) draft={:.1}ms ver={:.1}ms",
                    s.accepted,
                    s.drafted,
                    100.0 * s.accepted as f64 / s.drafted.max(1) as f64,
                    s.draft_secs * 1e3,
                    s.verify_secs * 1e3
                )
            }).unwrap_or_default();
            println!(
                "[df2  ] median ({runs} runs): total={:.2} ms (RTFx={:.1}x, {:.2}x total) | dec={:.2} ms ({} toks, {:.1} tok/s, {:.2}x dec){spec_str} | exact={exact} | VRAM={:.2} GiB",
                med.total_ms,
                med.rtfx(),
                plain_tm.total_ms / med.total_ms.max(1e-6),
                med.dec_ms,
                med.n_tokens,
                med.dec_tok_s(),
                med.dec_tok_s() / plain_tm.dec_tok_s().max(1e-6),
                engine.gpu_mem_bytes as f64 / 1_073_741_824.0,
            );
            println!("transcript: {dtxt}");
            return Ok(());
        }
    }

    for _ in 0..warmup {
        let _ = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
    }
    let mut timings = Vec::with_capacity(runs);
    let mut last_text = String::new();
    let mut last_spec = None;
    for _ in 0..runs {
        let (text, tm) = engine.transcribe(&pcm, lang.as_deref(), &task, prompt.as_deref(), max_tokens)?;
        last_text = text;
        timings.push(tm);
        last_spec = engine.last_spec_stats.clone();
    }
    timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med = &timings[timings.len() / 2];

    println!("audio: {:.2}s ({} samples @ 16kHz)", dur_s, pcm.len());
    println!(
        "median ({} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks, {:.1} tok/s)",
        runs, med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens, med.dec_tok_s()
    );
    if let Some(s) = last_spec {
        let atr = if s.rounds > 0 { (s.accepted + s.rounds) as f64 / s.rounds as f64 } else { 1.0 };
        println!(
            "dflash: rounds={} acc={}/{} ({:.1}%, {atr:.2} tok/rnd) | draft={:.1}ms ver={:.1}ms | VRAM={:.2} GiB",
            s.rounds, s.accepted, s.drafted,
            100.0 * s.accepted as f64 / s.drafted.max(1) as f64,
            s.draft_secs * 1e3, s.verify_secs * 1e3,
            engine.gpu_mem_bytes as f64 / 1_073_741_824.0
        );
    }
    println!("transcript: {last_text}");
    Ok(())
}
