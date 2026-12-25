//! Shared benchmark frontend for Cohere and Nemotron.
use anyhow::{bail, Context, Result};
use lunatic_asr::{
    discover_vad_model, load_wav_16k_mono, AsrEngine, ModelFamily, SileroVad, TranscribeOptions,
    VadOptions, WhisperFilterOptions,
};
use std::path::{Path, PathBuf};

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

/// Resolve and load an optional Silero VAD v5/v6 model plus whether VAD is enabled by default.
///
/// Policy:
/// - Explicit `--vad-model <path>` loads that file (enabled by default unless `--no-vad`).
/// - Explicit `LUNATIC_VAD_MODEL` loads that file (errors if missing).
/// - Auto-discovered sibling/binary-adjacent Silero file loads automatically; enabled by default
///   for Whisper (unless `--no-vad`) and opt-in (`--vad` or HTTP `vad_filter=true`) for Cohere/Nemotron.
/// - Explicit `--vad` without any discoverable file errors with download instructions.
pub fn load_vad(
    model_dir: &Path,
    family: ModelFamily,
    vad_flag: bool,
    no_vad_flag: bool,
    vad_model: Option<&str>,
) -> Result<(Option<SileroVad>, bool)> {
    if vad_flag && no_vad_flag {
        bail!("cannot pass both --vad and --no-vad");
    }
    let env_path = std::env::var("LUNATIC_VAD_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let (path, explicit_model) = if let Some(p) = vad_model {
        (Some(PathBuf::from(p)), true)
    } else if let Some(p) = env_path {
        if !p.is_file() {
            bail!("LUNATIC_VAD_MODEL path does not exist: {}", p.display());
        }
        (Some(p), false)
    } else {
        (discover_vad_model(model_dir), false)
    };
    let Some(path) = path else {
        if vad_flag {
            bail!(
                "no Silero VAD model found; pass --vad-model <path> or place ggml-silero-v5.1.2.bin / silero-vad-v5.safetensors next to the model or binary"
            );
        }
        return Ok((None, false));
    };
    let vad = SileroVad::load(&path)?;
    let default_enabled = if no_vad_flag {
        false
    } else if vad_flag || explicit_model {
        true
    } else {
        family == ModelFamily::Whisper
    };
    eprintln!(
        "Silero VAD loaded from {} (default={})",
        path.display(),
        if default_enabled { "on" } else { "off" }
    );
    Ok((Some(vad), default_enabled))
}

fn cli_flag_value<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let Some(pos) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let val = args
        .get(pos + 1)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("{name} requires a value"))?;
    Ok(Some(val))
}

/// Parse Silero VAD tuning flags (`--vad-threshold`, `--vad-min-speech-ms`, `--vad-min-silence-ms`, `--vad-pad-ms`).
pub fn parse_vad_options(args: &[String]) -> Result<VadOptions> {
    let mut opts = VadOptions::default();
    if let Some(s) = cli_flag_value(args, "--vad-threshold")? {
        opts.threshold = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
            .with_context(|| format!("invalid value '{s}' for --vad-threshold (expected 0 < F < 1)"))?;
    }
    if let Some(s) = cli_flag_value(args, "--vad-min-speech-ms")? {
        opts.min_speech_ms = s
            .parse::<u32>()
            .with_context(|| format!("invalid value '{s}' for --vad-min-speech-ms (expected integer >= 0)"))?;
    }
    if let Some(s) = cli_flag_value(args, "--vad-min-silence-ms")? {
        opts.min_silence_ms = s
            .parse::<u32>()
            .with_context(|| format!("invalid value '{s}' for --vad-min-silence-ms (expected integer >= 0)"))?;
    }
    if let Some(s) = cli_flag_value(args, "--vad-pad-ms")? {
        opts.speech_pad_ms = s
            .parse::<u32>()
            .with_context(|| format!("invalid value '{s}' for --vad-pad-ms (expected integer >= 0)"))?;
    }
    Ok(opts)
}

/// Parse Whisper built-in silence/loop filter flags (`--no-whisper-filter`, `--no-speech-threshold`,
/// `--logprob-threshold`, `--compression-ratio-threshold`).
pub fn parse_whisper_filter_options(args: &[String]) -> Result<WhisperFilterOptions> {
    let mut opts = WhisperFilterOptions::default();
    if args.iter().any(|a| a == "--no-whisper-filter") {
        opts.enabled = false;
    }
    if let Some(s) = cli_flag_value(args, "--no-speech-threshold")? {
        opts.no_speech_threshold = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .with_context(|| format!("invalid value '{s}' for --no-speech-threshold (expected 0.0..=1.0)"))?;
    }
    if let Some(s) = cli_flag_value(args, "--logprob-threshold")? {
        opts.log_prob_threshold = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v <= 0.0)
            .with_context(|| format!("invalid value '{s}' for --logprob-threshold (expected finite <= 0.0)"))?;
    }
    if let Some(s) = cli_flag_value(args, "--compression-ratio-threshold")? {
        opts.compression_ratio_threshold = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .with_context(|| format!("invalid value '{s}' for --compression-ratio-threshold (expected finite > 0.0)"))?;
    }
    Ok(opts)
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
    use super::{
        load_vad, parse_device_arg, parse_vad_options, parse_whisper_filter_options, AsrDeviceArg,
    };
    use lunatic_asr::ModelFamily;
    use model::safetensors::write_safetensors;
    use std::path::Path;

    fn write_tiny_vad(path: &Path) {
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>, val: f32| {
            let ne: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(ne * 4);
            for _ in 0..ne {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            owned.push((name.to_string(), shape, bytes));
        };
        add("stft.conv.weight", vec![258, 1, 256], 0.0);
        add("encoder.0.conv.weight", vec![128, 129, 3], 0.0);
        add("encoder.0.conv.bias", vec![128], 0.0);
        add("encoder.1.conv.weight", vec![64, 128, 3], 0.0);
        add("encoder.1.conv.bias", vec![64], 0.0);
        add("encoder.2.conv.weight", vec![64, 64, 3], 0.0);
        add("encoder.2.conv.bias", vec![64], 0.0);
        add("encoder.3.conv.weight", vec![128, 64, 3], 0.0);
        add("encoder.3.conv.bias", vec![128], 0.0);
        add("decoder.lstm.weight_ih_l0", vec![512, 128], 0.0);
        add("decoder.lstm.weight_hh_l0", vec![512, 128], 0.0);
        add("decoder.lstm.bias_ih_l0", vec![512], 0.0);
        add("decoder.lstm.bias_hh_l0", vec![512], 0.0);
        add("decoder.output.weight", vec![1, 128, 1], 0.0);
        add("decoder.output.bias", vec![1], -5.0);
        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), "F32", s.as_slice(), v.as_slice()))
            .collect();
        write_safetensors(path, &refs).unwrap();
    }

    #[test]
    fn parse_device_arg_variants() {
        assert_eq!(parse_device_arg(None).unwrap(), AsrDeviceArg::Auto);
        assert_eq!(parse_device_arg(Some("auto")).unwrap(), AsrDeviceArg::Auto);
        assert_eq!(parse_device_arg(Some("CPU")).unwrap(), AsrDeviceArg::Cpu);
        assert_eq!(parse_device_arg(Some("2")).unwrap(), AsrDeviceArg::Gpu(2));
        assert!(parse_device_arg(Some("gpu")).is_err());
        assert!(parse_device_arg(Some("x")).is_err());
    }

    #[test]
    fn load_vad_respects_flags_and_family_defaults() {
        let dir = tempfile::tempdir().unwrap();
        // Conflicting flags always fail.
        assert!(load_vad(dir.path(), ModelFamily::Whisper, true, true, None).is_err());
        // Missing explicit model fails cleanly.
        let missing = dir.path().join("nope.bin");
        assert!(load_vad(dir.path(), ModelFamily::Whisper, false, false, missing.to_str()).is_err());

        // Auto-discovered model: Whisper defaults ON, Cohere defaults OFF.
        let vad_p = dir.path().join("silero-vad-v5.safetensors");
        write_tiny_vad(&vad_p);
        let (m, on) = load_vad(dir.path(), ModelFamily::Whisper, false, false, None).unwrap();
        assert!(m.is_some() && on, "Whisper should enable auto-discovered VAD by default");
        let (m, on) = load_vad(dir.path(), ModelFamily::Whisper, false, true, None).unwrap();
        assert!(m.is_some() && !on, "--no-vad disables Whisper default while keeping VAD available");
        let (m, on) = load_vad(dir.path(), ModelFamily::CohereTranscribe, false, false, None).unwrap();
        assert!(m.is_some() && !on, "Cohere should keep auto-discovered VAD opt-in by default");
        let (m, on) = load_vad(dir.path(), ModelFamily::CohereTranscribe, true, false, None).unwrap();
        assert!(m.is_some() && on, "--vad enables VAD for Cohere");
        let (m, on) =
            load_vad(dir.path(), ModelFamily::CohereTranscribe, false, false, vad_p.to_str()).unwrap();
        assert!(m.is_some() && on, "explicit --vad-model enables VAD by default");
    }

    #[test]
    fn parse_vad_and_whisper_filter_cli_flags() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
        let v = parse_vad_options(&s(&[
            "--vad-threshold", "0.42",
            "--vad-min-speech-ms", "80",
            "--vad-min-silence-ms", "300",
            "--vad-pad-ms", "250",
        ]))
        .unwrap();
        assert!((v.threshold - 0.42).abs() < 1e-6);
        assert_eq!(v.min_speech_ms, 80);
        assert_eq!(v.min_silence_ms, 300);
        assert_eq!(v.speech_pad_ms, 250);
        assert!(parse_vad_options(&s(&["--vad-threshold", "1.5"])).is_err());
        assert!(parse_vad_options(&s(&["--vad-min-speech-ms", "-1"])).is_err());

        let w = parse_whisper_filter_options(&s(&[
            "--no-whisper-filter",
            "--no-speech-threshold", "0.75",
            "--logprob-threshold", "-1.25",
            "--compression-ratio-threshold", "3.0",
        ]))
        .unwrap();
        assert!(!w.enabled);
        assert!((w.no_speech_threshold - 0.75).abs() < 1e-6);
        assert!((w.log_prob_threshold - (-1.25)).abs() < 1e-6);
        assert!((w.compression_ratio_threshold - 3.0).abs() < 1e-6);
        assert!(parse_whisper_filter_options(&s(&["--no-speech-threshold", "1.2"])).is_err());
        assert!(parse_whisper_filter_options(&s(&["--logprob-threshold", "0.5"])).is_err());
        assert!(parse_whisper_filter_options(&s(&["--compression-ratio-threshold", "0"])).is_err());
    }
}
