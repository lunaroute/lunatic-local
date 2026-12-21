//! Dedicated benchmark & parity harness for Qwen3-TTS-12Hz (`perf_tts`).
//!
//! Reports median & p95 TTFA, RTF / RTFx, codec frames/s, stage breakdown (`talker_ms`,
//! `predictor_ms`, `vocoder_ms`), voice enrollment latency, peak RSS, optional CPU-vs-Metal
//! parity, and optional `lunatic-asr` round-trip intelligibility (resampling 24 kHz -> 16 kHz).

use anyhow::{Context, Result};
use lunatic_tts::{
    encode_wav_pcm16_24k, prepare_reference_wav_24k, resample_poly_f32, rms_f32,
    SynthesizeOptions, TtsEngine,
};
use std::path::Path;
use std::time::Instant;

fn peak_rss_mib() -> f64 {
    #[cfg(unix)]
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut r) == 0 {
            #[cfg(target_os = "macos")]
            return r.ru_maxrss as f64 / (1024.0 * 1024.0);
            #[cfg(not(target_os = "macos"))]
            return r.ru_maxrss as f64 / 1024.0;
        }
    }
    0.0
}

fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f64 * p).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage: {} --model <DIR> --text <STR> [--lang auto|english|...] [--voice <NAME>] \
             [--ref-wav <WAV>] [--instruct <STR>] [--quant q8_0|f16] [--chunk-frames N] \
             [--max-tokens N] [--temp F] [--top-k N] [--top-p F] [--rep-penalty F] [--seed N] \
             [--runs N] [--warmup N] [--out <WAV>] [--asr-model <DIR>] [--asr-lang <LANG>] [--cpu]",
            args[0]
        );
        return Ok(());
    }
    let flag = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let has = |k: &str| args.iter().any(|a| a == k);
    fn parse_opt<T: std::str::FromStr>(raw: Option<&str>, name: &str, def: T) -> Result<T> {
        match raw {
            None => Ok(def),
            Some(s) => s
                .parse::<T>()
                .map_err(|_| anyhow::anyhow!("invalid value '{s}' for {name}")),
        }
    }

    let model_dir = Path::new(flag("--model").context("--model <DIR> required")?);
    let text = flag("--text").context("--text <STR> required")?;
    let lang = flag("--lang").unwrap_or("english");
    let voice = flag("--voice");
    let instruct = flag("--instruct");
    let quant = flag("--quant").unwrap_or("q8_0");
    let chunk_frames: usize = parse_opt(flag("--chunk-frames"), "--chunk-frames", 4)?;
    let max_tokens: usize = parse_opt(flag("--max-tokens"), "--max-tokens", 200)?;
    let temperature: f32 = parse_opt(flag("--temp"), "--temp", 0.6)?;
    let top_k: usize = parse_opt(flag("--top-k"), "--top-k", 25)?;
    let top_p: f32 = parse_opt(flag("--top-p"), "--top-p", 0.9)?;
    let rep_penalty: f32 = parse_opt(flag("--rep-penalty"), "--rep-penalty", 1.5)?;
    let seed: u64 = parse_opt(flag("--seed"), "--seed", 42)?;
    let warmup: usize = parse_opt(flag("--warmup"), "--warmup", 1)?;
    let runs: usize = parse_opt(flag("--runs"), "--runs", 3)?.max(1);

    let t_load = Instant::now();
    let mut engine = if has("--cpu") {
        TtsEngine::load_cpu(model_dir)?
    } else {
        TtsEngine::load(model_dir, Some(quant), None)?
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let spk = if let Some(ref_wav) = flag("--ref-wav") {
        let wav_bytes = std::fs::read(ref_wav).with_context(|| format!("read {ref_wav}"))?;
        let (pcm_24k, dur_ms) = prepare_reference_wav_24k(&wav_bytes)?;
        let te = Instant::now();
        let emb = engine.encode_speaker(&pcm_24k)?;
        let enroll_ms = te.elapsed().as_secs_f64() * 1e3;
        println!(
            "speaker enrolled: {ref_wav} ({dur_ms} ms trimmed @ 24kHz, dim={}, enroll_ms={enroll_ms:.1})",
            emb.dim()
        );
        Some(emb)
    } else {
        None
    };

    let opts = SynthesizeOptions {
        language: lang,
        voice,
        speaker: spk.as_ref(),
        instruct,
        max_tokens,
        temperature,
        top_k,
        top_p,
        repetition_penalty: rep_penalty,
        seed,
        streaming_chunk_frames: chunk_frames,
        ..Default::default()
    };

    println!(
        "model: {} ({} {}, quant={}) load_ms={load_ms:.1} chunk_frames={chunk_frames}",
        engine.info().name,
        engine.info().model_size,
        engine.info().variant.as_str(),
        if has("--cpu") { "cpu-fp32" } else { quant }
    );

    for _ in 0..warmup {
        let _ = engine.synthesize(text, &opts)?;
    }

    let mut ttfas = Vec::with_capacity(runs);
    let mut totals = Vec::with_capacity(runs);
    let mut rtfs = Vec::with_capacity(runs);
    let mut fps_list = Vec::with_capacity(runs);
    let mut talker_ms = 0.0;
    let mut prep_ms = 0.0;
    let mut prefill_ms = 0.0;
    let mut pred_ms = 0.0;
    let mut voc_ms = 0.0;
    let mut prefix_hits = 0usize;
    let mut last_pcm = Vec::new();
    let mut eos_hits = 0usize;
    let mut last_tm = None;

    for r in 0..runs {
        let (pcm, tm) = engine.synthesize(text, &opts)?;
        ttfas.push(tm.ttfa_ms);
        totals.push(tm.total_ms);
        rtfs.push(tm.rtf());
        fps_list.push(tm.frames_per_s());
        prep_ms += tm.prep_ms;
        prefill_ms += tm.prefill_ms;
        talker_ms += tm.talker_ms;
        pred_ms += tm.predictor_ms;
        voc_ms += tm.vocoder_ms;
        prefix_hits += tm.prefix_cache_hit_tokens;
        if tm.eos_hit {
            eos_hits += 1;
        }
        println!(
            "  run {}: frames={} audio={:.2}s ttfa={:.1}ms prep={:.1}ms prefill={:.1}ms total={:.1}ms rtf={:.3} ({:.1} fps) prefix_hit={} stop={} rms={:.4}",
            r + 1,
            tm.frames,
            tm.audio_s(),
            tm.ttfa_ms,
            tm.prep_ms,
            tm.prefill_ms,
            tm.total_ms,
            tm.rtf(),
            tm.frames_per_s(),
            tm.prefix_cache_hit_tokens,
            tm.stop_reason.as_str(),
            rms_f32(&pcm),
        );
        last_pcm = pcm;
        last_tm = Some(tm);
    }

    let med_ttfa = percentile(&mut ttfas, 0.50);
    let p95_ttfa = percentile(&mut ttfas, 0.95);
    let med_total = percentile(&mut totals, 0.50);
    let med_rtf = percentile(&mut rtfs, 0.50);
    let med_fps = percentile(&mut fps_list, 0.50);
    let inv_r = 1.0 / runs as f64;
    let rss_mib = peak_rss_mib();
    let _ = last_tm;

    println!(
        "SUMMARY ({runs} runs): ttfa_med={med_ttfa:.1}ms ttfa_p95={p95_ttfa:.1}ms | \
         total_med={med_total:.1}ms | rtf={med_rtf:.3} (rtfx={:.2}x) | {:.1} frames/s | \
         prep={:.1}ms prefill={:.1}ms talker={:.1}ms pred={:.1}ms voc={:.1}ms prefix_hit={:.1} | eos={eos_hits}/{runs} | peak_rss={rss_mib:.1} MiB",
        if med_rtf > 0.0 { 1.0 / med_rtf } else { 0.0 },
        med_fps,
        prep_ms * inv_r,
        prefill_ms * inv_r,
        talker_ms * inv_r,
        pred_ms * inv_r,
        voc_ms * inv_r,
        prefix_hits as f64 * inv_r,
    );

    if let Some(out_wav) = flag("--out") {
        let wav = encode_wav_pcm16_24k(&last_pcm);
        std::fs::write(out_wav, &wav).with_context(|| format!("write {out_wav}"))?;
        println!("wrote: {out_wav} ({:.2}s, {} bytes)", last_pcm.len() as f64 / 24_000.0, wav.len());
    }

    if let Some(asr_dir) = flag("--asr-model") {
        let pcm_16k = resample_poly_f32(&last_pcm, 24_000, 16_000);
        let mut asr = lunatic_asr::AsrEngine::load(Path::new(asr_dir), None, None)?;
        let asr_lang = flag("--asr-lang").map(str::to_owned);
        let (transcript, atm) = asr.transcribe(
            &pcm_16k,
            &lunatic_asr::TranscribeOptions {
                language: asr_lang,
                ..Default::default()
            },
        )?;
        println!("ASR round-trip ({:.1} ms): {transcript}", atm.total_ms);
    }

    Ok(())
}
