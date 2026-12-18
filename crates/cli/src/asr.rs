//! Shared backend selection for transcribe and the two ASR benchmarks.
use anyhow::{Context, Result};
use model::cohere_asr::{CohereQuant, CohereTiming, WeightFmt};
use model::cohere_audio::load_wav_16k_mono;
use std::path::Path;

pub enum Model {
    Cohere(CohereQuant),
    Nemotron(WeightFmt),
    #[cfg(feature = "vulkan")]
    Whisper(CohereQuant),
}

pub enum Engine {
    #[cfg(feature = "cuda")]
    CohereCuda(cuda::CohereAsrCuda),
    #[cfg(feature = "cuda")]
    NemotronCuda(cuda::NemotronAsrCuda),
    // Drop the engine and its buffers before the device.
    #[cfg(feature = "vulkan")]
    Cohere(model::cohere_asr_gpu::CohereAsrGpu, vk::Gpu),
    #[cfg(feature = "vulkan")]
    Nemotron(model::nemotron_asr_gpu::NemotronAsrGpu, vk::Gpu),
    #[cfg(feature = "vulkan")]
    Whisper(model::whisper_gpu::WhisperGpu, vk::Gpu),
}

impl Engine {
    pub fn load(dir: &Path, model: Model, device: Option<usize>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if !cfg!(feature = "vulkan")
            || device.is_some()
            || cuda::runtime::Device::count().unwrap_or(0) > 0
        {
            match model {
                Model::Cohere(q) => return Ok(Self::CohereCuda(cuda::CohereAsrCuda::load(dir, q, device)?)),
                Model::Nemotron(q) => return Ok(Self::NemotronCuda(cuda::NemotronAsrCuda::load(dir, q, device)?)),
                #[cfg(feature = "vulkan")]
                Model::Whisper(_) => {} // Vulkan / Metal only
            }
        }
        #[cfg(feature = "vulkan")]
        {
            let _ = device;
            let gpu = vk::Gpu::new()?;
            Ok(match model {
                Model::Cohere(q) => Self::Cohere(
                    model::cohere_asr_gpu::CohereAsrGpu::load(&gpu, dir, q)?,
                    gpu,
                ),
                Model::Nemotron(q) => Self::Nemotron(
                    model::nemotron_asr_gpu::NemotronAsrGpu::load(&gpu, dir, q)?,
                    gpu,
                ),
                Model::Whisper(q) => Self::Whisper(
                    model::whisper_gpu::WhisperGpu::load(&gpu, dir, q)?,
                    gpu,
                ),
            })
        }
        #[cfg(not(feature = "vulkan"))]
        unreachable!()
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        self.transcribe_with_task(pcm, lang, mode, "transcribe", max_tokens)
    }

    pub fn transcribe_with_task(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        match self {
            #[cfg(feature = "cuda")]
            Self::CohereCuda(e) => e.transcribe(pcm, lang, mode, true, max_tokens),
            #[cfg(feature = "cuda")]
            Self::NemotronCuda(e) => e.transcribe(pcm, lang),
            #[cfg(feature = "vulkan")]
            Self::Cohere(e, gpu) => e.transcribe(gpu, pcm, lang, mode, true, max_tokens),
            #[cfg(feature = "vulkan")]
            Self::Nemotron(e, gpu) => e.transcribe(gpu, pcm, lang),
            #[cfg(feature = "vulkan")]
            Self::Whisper(e, gpu) => e.transcribe(gpu, pcm, lang, task, max_tokens),
        }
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
        println!("Usage: {} --model <DIR> (--wav <FILE> | --wav-list <TSV>) [--lang en|de|fr|auto] [--quant f16|bf16|q8_0|q5_0|q4_1|q4_0] [--runs N] [--warmup N] [--device N]", args[0]);
        if cohere {
            println!("Cohere: [--mode verbatim|clean] [--max-tokens N] [--quant hybrid|hybrid_q4|q8_q4_1|<enc>:<dec>]");
        }
        return Ok(());
    }
    let dir = Path::new(flag("--model").context("--model <DIR> required")?);
    let model = if cohere {
        Model::Cohere(CohereQuant::from_str(flag("--quant").unwrap_or("hybrid"))?)
    } else {
        Model::Nemotron(WeightFmt::from_str(flag("--quant").unwrap_or("q4_1"))?)
    };
    let mode = flag("--mode").unwrap_or("verbatim");
    let max_tokens = num("--max-tokens", 448);
    let load = || Engine::load(dir, model, flag("--device").map(str::parse).transpose()?);
    if let Some(list) = flag("--wav-list") {
        let lines = std::fs::read_to_string(list).with_context(|| format!("read {list}"))?;
        let mut engine = load()?;
        for line in lines.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let mut fields = line.split('\t');
            let id = fields.next().unwrap_or("");
            let lang = fields.next().unwrap_or("en");
            let (pcm, _) =
                load_wav_16k_mono(Path::new(fields.next().context("missing WAV path")?))?;
            let (text, tm) = engine.transcribe(&pcm, Some(lang), mode, max_tokens)?;
            println!("{id}\t{:.2}\t{text}", tm.total_ms);
        }
        return Ok(());
    }
    let path = Path::new(flag("--wav").context("--wav <FILE> or --wav-list <TSV> required")?);
    let (pcm, dur) = load_wav_16k_mono(path)?;
    anyhow::ensure!(!pcm.is_empty(), "empty audio file {}", path.display());
    let mut engine = load()?;
    let mut run = || engine.transcribe(&pcm, flag("--lang"), mode, max_tokens);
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
    let rate = if cohere {
        format!(", {:.1} tok/s", med.dec_tok_s())
    } else {
        String::new()
    };
    println!("audio: {dur:.2}s ({} samples @ 16kHz)", pcm.len());
    println!("median ({runs} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks{rate})", med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens);
    println!("transcript: {last}");
    Ok(())
}
