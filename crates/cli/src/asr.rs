//! Shared benchmark frontend for Cohere and Nemotron.
use anyhow::{Context, Result};
use lunatic_asr::{load_wav_16k_mono, AsrEngine, ModelFamily, TranscribeOptions};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrDeviceArg {
    Auto,
    Cpu,
    Gpu(usize),
}

pub fn parse_device_arg(s: Option<&str>) -> Result<AsrDeviceArg> {
    match s {
        None => Ok(AsrDeviceArg::Auto),
        Some(v) => {
            let t = v.trim();
            if t.eq_ignore_ascii_case("auto") {
                Ok(AsrDeviceArg::Auto)
            } else if t.eq_ignore_ascii_case("cpu") {
                Ok(AsrDeviceArg::Cpu)
            } else {
                let n: usize = t.parse().with_context(|| {
                    format!("invalid --device value '{v}' (expected numeric GPU ordinal, 'cpu', or 'auto')")
                })?;
                Ok(AsrDeviceArg::Gpu(n))
            }
        }
    }
}

pub fn load_engine(dir: &Path, quant: Option<&str>, device: Option<&str>) -> Result<AsrEngine> {
    match parse_device_arg(device)? {
        AsrDeviceArg::Auto => AsrEngine::load(dir, quant, None),
        AsrDeviceArg::Cpu => AsrEngine::load_cpu(dir, quant),
        AsrDeviceArg::Gpu(n) => AsrEngine::load(dir, quant, Some(n)),
    }
}

pub fn benchmark(cohere: bool) -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let flag = |key: &str| args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str());
    let num = |key, default| {
        flag(key)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default)
    };
    if args.len() == 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: {} --model <DIR> (--wav <FILE> | --wav-list <TSV>) [--lang en|de|fr|auto] [--quant f16|bf16|q8_0|q5_0|q4_1|q4_0] [--runs N] [--warmup N] [--device N|cpu]", args[0]);
        if cohere {
            println!("Cohere: [--mode verbatim|clean] [--max-tokens N] [--quant hybrid|hybrid_q4|q8_q4_1|<enc>:<dec>]");
            println!("Whisper: [--task transcribe|translate] [--max-tokens N] [--device cpu] (CPU engine; WHISPER_DYNAMIC=1 trims trailing silence)");
        }
        return Ok(());
    }
    let dir = Path::new(flag("--model").context("--model <DIR> required")?);
    let family = if cohere { ModelFamily::CohereTranscribe } else { ModelFamily::NemotronAsr };
    anyhow::ensure!(lunatic_asr::inspect_model(dir)?.is_some_and(|m| m.family == family), "expected {} checkpoint", family.as_str());
    let mut opts = TranscribeOptions {
        language: flag("--lang").map(str::to_owned),
        mode: flag("--mode").unwrap_or("verbatim").to_owned(),
        max_tokens: num("--max-tokens", 448),
        ..Default::default()
    };
    let load = || load_engine(dir, flag("--quant"), flag("--device"));
    if let Some(list) = flag("--wav-list") {
        let lines = std::fs::read_to_string(list).with_context(|| format!("read {list}"))?;
        let mut engine = load()?;
        for line in lines.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let mut fields = line.split('\t');
            let id = fields.next().unwrap_or("");
            opts.language = Some(fields.next().unwrap_or("en").to_owned());
            let (pcm, _) = load_wav_16k_mono(Path::new(fields.next().context("missing WAV path")?))?;
            let (text, tm) = engine.transcribe(&pcm, &opts)?;
            println!("{id}\t{:.2}\t{text}", tm.total_ms);
        }
        return Ok(());
    }
    let path = Path::new(flag("--wav").context("--wav <FILE> or --wav-list <TSV> required")?);
    let (pcm, dur) = load_wav_16k_mono(path)?;
    anyhow::ensure!(!pcm.is_empty(), "empty audio file {}", path.display());
    let mut engine = load()?;
    let mut run = || engine.transcribe(&pcm, &opts);
    for _ in 0..num("--warmup", 1) {
        run()?;
    }
    let runs = num("--runs", if cohere { 3 } else { 5 }).max(1);
    let mut timings = Vec::with_capacity(runs);
    let mut last = String::new();
    for _ in 0..runs {
        let (text, tm) = run()?;
        last = text;
        timings.push(tm);
    }
    timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med = &timings[runs / 2];
    let rate = if cohere { format!(", {:.1} tok/s", med.dec_tok_s()) } else { String::new() };
    println!("audio: {dur:.2}s ({} samples @ 16kHz)", pcm.len());
    println!("median ({runs} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks{rate})", med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens);
    println!("transcript: {last}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_device_arg, AsrDeviceArg};

    #[test]
    fn parse_device_arg_variants() {
        assert_eq!(parse_device_arg(None).unwrap(), AsrDeviceArg::Auto);
        assert_eq!(parse_device_arg(Some("auto")).unwrap(), AsrDeviceArg::Auto);
        assert_eq!(parse_device_arg(Some("CPU")).unwrap(), AsrDeviceArg::Cpu);
        assert_eq!(parse_device_arg(Some("2")).unwrap(), AsrDeviceArg::Gpu(2));
        assert!(parse_device_arg(Some("gpu")).is_err());
        assert!(parse_device_arg(Some("x")).is_err());
    }
}
