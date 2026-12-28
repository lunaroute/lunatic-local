//! Latency/RTF, gallery scaling and memory benchmark for the SpeechBrain ECAPA-TDNN Voice ID
//! engine (native CUDA when a GPU is available, else the Vulkan/Metal `gpu` engine, else the CPU
//! engine; `--device` selects).
//!
//! Measures cold checkpoint load (SHA-256 verified), warm embedding latency and RTFx after
//! `--warmup` passes, peak RSS (`getrusage`), candidate-matching latency for
//! `--gallery-sizes`, and optionally verifies the loaded checkpoint against the golden
//! `.npy` fixtures written by `tools/voice_id_reference/export_ecapa.py --fixture-out`.

use anyhow::{Context, Result};
use lunatic_asr::voice_id::{
    CandidateProfile, OperatingPoint, SpeakerEmbedding, SpeakerEmbeddingEngine, SpeakerRecognizer,
    MAX_CANDIDATES, MIN_EMBED_SPEECH_MS,
};
use model::cohere_audio::load_wav_16k_mono;
use model::speaker_embedding::{FbankFrontend, SpeakerEmbeddingConfig};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Golden-fixture parity bounds (CPU / FP32 matches SpeechBrain to `< 1e-4`; CUDA TF32 matches
/// to `cosine > 0.99999` and `< 1e-3` max_abs, same bound as `voice_id_cuda.rs`).
const MAX_ABS_BOUND: f32 = 1e-4;
const CUDA_TF32_MAX_ABS_BOUND: f32 = 1e-3;
const MIN_COSINE: f32 = 0.99999;

/// Peak resident set size of this process in bytes (`ru_maxrss` is bytes on macOS, KiB on Linux).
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Parse `--gallery-sizes` (`10,50,100,1000`): positive, unique, at most `MAX_CANDIDATES`.
fn parse_gallery_sizes(raw: &str) -> Result<Vec<usize>> {
    let mut sizes: Vec<usize> = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let n: usize = s
            .parse()
            .with_context(|| format!("invalid gallery size '{s}'"))?;
        anyhow::ensure!(
            (1..=MAX_CANDIDATES).contains(&n),
            "gallery size {n} must be in 1..={MAX_CANDIDATES}"
        );
        if !sizes.contains(&n) {
            sizes.push(n);
        }
    }
    anyhow::ensure!(!sizes.is_empty(), "--gallery-sizes must list at least one size");
    Ok(sizes)
}

/// Deterministic xorshift64* PRNG so synthetic galleries are reproducible without a `rand` dependency.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)` from the top 24 bits.
    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        bits * 2.0 - 1.0
    }
}

/// Deterministic gallery of `n` single-embedding candidates; candidate 0 is the probe itself.
fn synthetic_gallery(model_key: &str, dim: usize, n: usize, probe: &[f32]) -> Vec<CandidateProfile> {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|i| {
            let mut v: Vec<f32> = if i == 0 {
                probe.to_vec()
            } else {
                (0..dim).map(|_| rng.next_signed()).collect()
            };
            if i != 0 {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for x in &mut v {
                        *x /= norm;
                    }
                } else {
                    v[0] = 1.0;
                }
            }
            CandidateProfile {
                id: format!("synthetic-{i}"),
                name: None,
                model_key: model_key.to_string(),
                embeddings: vec![v],
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
struct GalleryPoint {
    candidates: usize,
    median_ms: f64,
    matches_per_s: f64,
    top1_outcome: String,
}

#[derive(Debug, Clone)]
struct ParityReport {
    reference_dir: String,
    audio_s: f64,
    fbank_max_abs_diff: f32,
    embedding_max_abs_diff: f32,
    embedding_max_abs_bound: f32,
    cosine: f32,
    pass: bool,
}

struct Options {
    model_dir: PathBuf,
    wav: PathBuf,
    runs: usize,
    warmup: usize,
    gallery_sizes: Vec<usize>,
    parity_dir: Option<PathBuf>,
    device: Option<String>,
    profile: bool,
}

struct Report {
    model_name: String,
    model_key: String,
    dimension: usize,
    model_bytes: u64,
    load_ms: f64,
    backend: &'static str,
    operating_point: Option<OperatingPoint>,
    audio_path: String,
    audio_s: f64,
    samples: usize,
    speech_ms: u32,
    runs: usize,
    warmup: usize,
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    rtfx: f64,
    peak_rss_bytes: u64,
    gallery: Vec<GalleryPoint>,
    parity: Option<ParityReport>,
    profile: Option<lunatic_asr::voice_id::VoiceIdStageProfile>,
}

impl Report {
    fn to_json(&self) -> serde_json::Value {
        let operating_point = self.operating_point.map(|op| {
            serde_json::json!({
                "accept_threshold": op.accept_threshold,
                "ambiguity_margin": op.ambiguity_margin,
                "min_speech_ms": op.min_speech_ms,
                "overlap_threshold": op.overlap_threshold,
            })
        });
        let parity = self.parity.as_ref().map(|p| {
            serde_json::json!({
                "reference_dir": p.reference_dir,
                "audio_s": p.audio_s,
                "fbank_max_abs_diff": p.fbank_max_abs_diff,
                "embedding_max_abs_diff": p.embedding_max_abs_diff,
                "cosine": p.cosine,
                "max_abs_bound": p.embedding_max_abs_bound,
                "min_cosine": MIN_COSINE,
                "pass": p.pass,
            })
        });
        serde_json::json!({
            "model": {
                "name": self.model_name,
                "model_key": self.model_key,
                "dimension": self.dimension,
                "model_bytes": self.model_bytes,
                "load_ms": self.load_ms,
                "backend": self.backend,
                "calibrated": self.operating_point.is_some(),
                "operating_point": operating_point,
            },
            "audio": {
                "path": self.audio_path,
                "duration_s": self.audio_s,
                "samples": self.samples,
                "speech_ms": self.speech_ms,
            },
            "runs": self.runs,
            "warmup": self.warmup,
            "embedding": {
                "median_ms": self.median_ms,
                "min_ms": self.min_ms,
                "max_ms": self.max_ms,
                "rtfx": self.rtfx,
            },
            "peak_rss_bytes": self.peak_rss_bytes,
            "gallery": self.gallery.iter().map(|g| serde_json::json!({
                "candidates": g.candidates,
                "median_ms": g.median_ms,
                "matches_per_s": g.matches_per_s,
                "top1_outcome": g.top1_outcome,
            })).collect::<Vec<_>>(),
            "parity": parity,
            "profile": self.profile.map(|p| serde_json::json!({
                "frames": p.frames,
                "h2d_ms": p.h2d_ms,
                "fbank_ms": p.fbank_ms,
                "block0_ms": p.block0_ms,
                "se_tdnn1_ms": p.se_tdnn1_ms,
                "res2net_ms": p.res2net_ms,
                "se_tdnn2_ms": p.se_tdnn2_ms,
                "se_gate_ms": p.se_gate_ms,
                "mfa_ms": p.mfa_ms,
                "asp_ms": p.asp_ms,
                "fc_fin_ms": p.fc_fin_ms,
                "d2h_ms": p.d2h_ms,
                "total_ms": p.total_ms,
            })),
        })
    }

    fn render_text(&self) -> String {
        let mut out = String::new();
        let op = match &self.operating_point {
            Some(op) => format!(
                "calibrated (accept_threshold={} ambiguity_margin={} min_speech_ms={} overlap_threshold={})",
                op.accept_threshold, op.ambiguity_margin, op.min_speech_ms, op.overlap_threshold
            ),
            None => "uncalibrated (no operating_point in config.json)".to_string(),
        };
        out.push_str(&format!(
            "model {} key={} dimension={} bytes={} load={:.1} ms backend={}\n",
            self.model_name, self.model_key, self.dimension, self.model_bytes, self.load_ms, self.backend
        ));
        out.push_str(&format!("{op}\n"));
        out.push_str(&format!(
            "audio {} {:.2} s ({} samples), speech_ms={} | {runs} runs after {warmup} warmup\n",
            self.audio_path,
            self.audio_s,
            self.samples,
            self.speech_ms,
            runs = self.runs,
            warmup = self.warmup
        ));
        out.push_str(&format!(
            "embedding median {:.1} ms (min {:.1}, max {:.1})  RTFx {:.1}\n",
            self.median_ms, self.min_ms, self.max_ms, self.rtfx
        ));
        out.push_str(&format!(
            "peak RSS {:.1} MB ({} bytes)\n",
            self.peak_rss_bytes as f64 / 1e6,
            self.peak_rss_bytes
        ));
        for g in &self.gallery {
            out.push_str(&format!(
                "gallery {:>5} candidates: median {:.4} ms  {:.0} matches/s  top1={}\n",
                g.candidates, g.median_ms, g.matches_per_s, g.top1_outcome
            ));
        }
        if let Some(p) = &self.profile {
            let gpu_sum = p.fbank_ms + p.block0_ms + p.se_tdnn1_ms + p.res2net_ms + p.se_tdnn2_ms
                + p.se_gate_ms + p.mfa_ms + p.asp_ms + p.fc_fin_ms;
            out.push_str(&format!(
                "profile (T={}): total={:.3} ms (gpu_sum={:.3} ms) | h2d={:.3} fbank={:.3} b0={:.3} tdnn1={:.3} res2={:.3} tdnn2={:.3} se={:.3} mfa={:.3} asp={:.3} fc={:.3} d2h={:.3}\n",
                p.frames, p.total_ms, gpu_sum, p.h2d_ms, p.fbank_ms, p.block0_ms, p.se_tdnn1_ms,
                p.res2net_ms, p.se_tdnn2_ms, p.se_gate_ms, p.mfa_ms, p.asp_ms, p.fc_fin_ms, p.d2h_ms
            ));
        }
        if let Some(p) = &self.parity {
            out.push_str(&format!(
                "parity {} ({} s): fbank max |diff| {:.2e}, embedding max |diff| {:.2e}, cosine {:.6} (bounds {:.0e} / {:.5}) {}\n",
                p.reference_dir,
                p.audio_s,
                p.fbank_max_abs_diff,
                p.embedding_max_abs_diff,
                p.cosine,
                p.embedding_max_abs_bound,
                MIN_COSINE,
                if p.pass { "PASS" } else { "FAIL" }
            ));
        }
        out
    }
}

fn read_npy_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    anyhow::ensure!(
        bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY",
        "bad npy magic in {}",
        path.display()
    );
    let (hdr_len, hdr_start) = match bytes[6] {
        1 if bytes.len() >= 10 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            12usize,
        ),
        other => anyhow::bail!("unsupported npy version {other} in {}", path.display()),
    };
    let hdr_end = hdr_start + hdr_len;
    anyhow::ensure!(
        bytes.len() >= hdr_end,
        "truncated npy header in {}",
        path.display()
    );
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_end])?;
    anyhow::ensure!(
        hdr.contains("'<f4'") || hdr.contains("\"<f4\""),
        "npy must be little-endian f32: {hdr}"
    );
    anyhow::ensure!(
        !hdr.contains("'fortran_order': True") && !hdr.contains("\"fortran_order\": True"),
        "npy must be C order"
    );
    let data = &bytes[hdr_end..];
    anyhow::ensure!(
        data.len() % 4 == 0,
        "npy float32 data size {} not divisible by 4",
        data.len()
    );
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Compare the loaded checkpoint against `export_ecapa.py --fixture-wav` golden `.npy` fixtures.
fn parity_check(
    model_dir: &Path,
    engine: &SpeakerEmbeddingEngine,
    ref_dir: &Path,
) -> Result<ParityReport> {
    let cfg = SpeakerEmbeddingConfig::from_dir(model_dir)?
        .with_context(|| format!("--parity needs a ecapa_tdnn_speaker config in {}", model_dir.display()))?;
    let frontend = FbankFrontend::new(&cfg.fbank)?;
    let (pcm, audio_s) = load_wav_16k_mono(&ref_dir.join("audio.wav"))?;
    anyhow::ensure!(!pcm.is_empty(), "empty reference audio in {}", ref_dir.display());
    let (feats, _t) = frontend.extract(&pcm)?;
    let ref_fbank = read_npy_f32(&ref_dir.join("fbank.npy"))?;
    anyhow::ensure!(
        ref_fbank.len() == feats.len(),
        "fbank frame count mismatch: reference {} != rust {}",
        ref_fbank.len(),
        feats.len()
    );
    let fbank_max_abs_diff = feats
        .iter()
        .zip(&ref_fbank)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let emb = engine.embed_16k_raw(&pcm)?;
    let ref_emb = read_npy_f32(&ref_dir.join("norm_emb.npy"))?;
    anyhow::ensure!(
        ref_emb.len() == emb.len(),
        "embedding dimension mismatch: reference {} != rust {}",
        ref_emb.len(),
        emb.len()
    );
    let embedding_max_abs_diff = emb
        .iter()
        .zip(&ref_emb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f32 = emb.iter().zip(&ref_emb).map(|(a, b)| a * b).sum();
    let n1: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = ref_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cosine = dot / (n1 * n2);
    let use_tf32_bound = engine.backend().as_str() == "cuda"
        && std::env::var("LUNATIC_VOICE_ID_FP32").ok().as_deref() != Some("1");
    let embedding_max_abs_bound = if use_tf32_bound {
        CUDA_TF32_MAX_ABS_BOUND
    } else {
        MAX_ABS_BOUND
    };
    let pass = fbank_max_abs_diff < MAX_ABS_BOUND
        && embedding_max_abs_diff < embedding_max_abs_bound
        && cosine > MIN_COSINE;
    Ok(ParityReport {
        reference_dir: ref_dir.display().to_string(),
        audio_s,
        fbank_max_abs_diff,
        embedding_max_abs_diff,
        embedding_max_abs_bound,
        cosine,
        pass,
    })
}

/// Benchmark one checkpoint on one clip: cold load, warm embedding latency/RTFx, peak RSS,
/// synthetic gallery matching latency and optional golden-fixture parity.
fn measure(opts: &Options) -> Result<Report> {
    anyhow::ensure!(opts.runs >= 1, "--runs must be >= 1");
    let model_bytes = std::fs::metadata(opts.model_dir.join("model.safetensors"))?.len();
    let started = Instant::now();
    let engine = lunatic_asr::voice_id::load_speaker_engine(&opts.model_dir, opts.device.as_deref())?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    let info = engine.info().clone();

    let (pcm, audio_s) = load_wav_16k_mono(&opts.wav)?;
    anyhow::ensure!(!pcm.is_empty(), "empty audio file {}", opts.wav.display());
    let samples = pcm.len();

    let mut last: Option<SpeakerEmbedding> = None;
    let mut warmup_emb = None;
    for _ in 0..opts.warmup {
        warmup_emb = Some(
            engine
                .embed_pcm(&pcm, 16_000, None)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
        );
    }
    let mut timings: Vec<f64> = Vec::with_capacity(opts.runs);
    for _ in 0..opts.runs {
        let t = Instant::now();
        let emb = engine
            .embed_pcm(&pcm, 16_000, None)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        timings.push(t.elapsed().as_secs_f64() * 1000.0);
        last = Some(emb);
    }
    let emb = last.or(warmup_emb).context("at least one embedding run required")?;
    let median_ms = median(timings.clone());
    let min_ms = timings.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = timings.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let rtfx = if median_ms > 0.0 {
        audio_s / (median_ms / 1000.0)
    } else {
        0.0
    };
    let rss = peak_rss_bytes();

    let op = OperatingPoint {
        accept_threshold: 0.5,
        ambiguity_margin: 0.1,
        min_speech_ms: MIN_EMBED_SPEECH_MS,
        overlap_threshold: 0.3,
    };
    let mut gallery = Vec::with_capacity(opts.gallery_sizes.len());
    for &n in &opts.gallery_sizes {
        let candidates =
            synthetic_gallery(&info.model_key, info.dimension, n, &emb.vector);
        let mut ms = Vec::with_capacity(opts.runs);
        let mut top1 = String::new();
        for _ in 0..opts.runs {
            let t = Instant::now();
            let result = SpeakerRecognizer::match_embedding(&emb, &candidates, &op)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
            top1 = result.outcome.as_str().to_string();
        }
        let med = median(ms);
        gallery.push(GalleryPoint {
            candidates: n,
            median_ms: med,
            matches_per_s: if med > 0.0 { 1000.0 / med } else { 0.0 },
            top1_outcome: top1,
        });
    }

    let parity = match &opts.parity_dir {
        Some(ref_dir) => Some(parity_check(&opts.model_dir, &engine, ref_dir)?),
        None => None,
    };
    let profile = if opts.profile {
        engine.profile_16k(&pcm)?
    } else {
        None
    };

    Ok(Report {
        model_name: info.name,
        model_key: info.model_key,
        dimension: info.dimension,
        model_bytes,
        load_ms,
        backend: engine.backend().as_str(),
        operating_point: info.operating_point,
        audio_path: opts.wav.display().to_string(),
        audio_s,
        samples,
        speech_ms: emb.speech_ms,
        runs: opts.runs,
        warmup: opts.warmup,
        median_ms,
        min_ms,
        max_ms,
        rtfx,
        peak_rss_bytes: rss,
        gallery,
        parity,
        profile,
    })
}

fn usage() {
    println!(
        "Usage: perf_voice_id --model <SPK_DIR> --wav <FILE> [--runs 3] [--warmup 1] [--gallery-sizes 10,50,100,1000] [--parity <REF_DIR>] [--device <N|cpu|auto>] [--profile] [--json]"
    );
}

fn run() -> Result<i32> {
    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let has = |k: &str| args.iter().any(|a| a == k);
    if has("--help") || has("-h") || args.len() < 2 {
        usage();
        return Ok(0);
    }
    let model_dir = PathBuf::from(flag_s("--model").context("--model <SPK_DIR> required")?);
    let wav = PathBuf::from(flag_s("--wav").context("--wav <FILE> required")?);
    let parse_u = |flag: &str, default: usize| -> Result<usize> {
        match flag_s(flag) {
            None => Ok(default),
            Some(raw) => raw
                .parse::<usize>()
                .with_context(|| format!("invalid value '{raw}' for {flag}")),
        }
    };
    let runs = parse_u("--runs", 3)?;
    let warmup = parse_u("--warmup", 1)?;
    let gallery_sizes = match flag_s("--gallery-sizes") {
        Some(raw) => parse_gallery_sizes(&raw)?,
        None => vec![10, 50, 100, 1_000],
    };
    let parity_dir = flag_s("--parity").map(PathBuf::from);
    let opts = Options {
        model_dir,
        wav,
        runs,
        warmup,
        gallery_sizes,
        parity_dir,
        device: flag_s("--device"),
        profile: has("--profile"),
    };
    let report = measure(&opts)?;
    if has("--json") {
        println!("{}", serde_json::to_string_pretty(&report.to_json())?);
    } else {
        print!("{}", report.render_text());
    }
    Ok(if report.parity.as_ref().is_some_and(|p| !p.pass) {
        1
    } else {
        0
    })
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("perf_voice_id: {e:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::speaker_embedding::write_tiny_ecapa_dir;

    fn tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * std::f32::consts::PI * freq_hz * i as f32 / 16_000.0).sin() * amp)
            .collect()
    }

    #[test]
    fn measure_reports_gallery_scaling_and_json_shape() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), None).unwrap();
        let wav = dir.path().join("clip.wav");
        let pcm = tone(32_000, 220.0, 0.3);
        std::fs::write(&wav, model::qwen3_tts_audio::encode_wav_pcm16(&pcm, 16_000)).unwrap();

        let sizes = parse_gallery_sizes("10,50,100,1000").unwrap();
        assert_eq!(sizes, vec![10, 50, 100, 1000]);
        let report = measure(&Options {
            model_dir: dir.path().to_path_buf(),
            wav,
            runs: 2,
            warmup: 1,
            gallery_sizes: sizes,
            parity_dir: None,
            device: None,
            profile: false,
        })
        .unwrap();
        let json = report.to_json();
        assert_eq!(json["model"]["dimension"], 16);
        assert!(json["model"]["model_key"]
            .as_str()
            .unwrap()
            .starts_with("ecapa_tdnn_speaker:v1:16:"));
        assert!(json["model"]["model_bytes"].as_u64().unwrap() > 0);
        assert!(json["model"]["load_ms"].as_f64().unwrap() > 0.0);
        assert_eq!(json["model"]["calibrated"], false);
        assert!(json["model"]["operating_point"].is_null());
        assert_eq!(json["runs"], 2);
        assert_eq!(json["warmup"], 1);
        assert!((json["audio"]["duration_s"].as_f64().unwrap() - 2.0).abs() < 1e-6);
        assert!(json["embedding"]["median_ms"].as_f64().unwrap() > 0.0);
        assert!(json["embedding"]["min_ms"].as_f64().unwrap() > 0.0);
        assert!(
            json["embedding"]["max_ms"].as_f64().unwrap()
                >= json["embedding"]["min_ms"].as_f64().unwrap()
        );
        assert!(json["embedding"]["rtfx"].as_f64().unwrap() > 0.0);
        assert!(json["peak_rss_bytes"].as_u64().unwrap() > 0);
        let gallery = json["gallery"].as_array().unwrap();
        assert_eq!(gallery.len(), 4);
        for (g, expected) in gallery.iter().zip([10usize, 50, 100, 1000]) {
            assert_eq!(g["candidates"], expected);
            assert!(g["median_ms"].as_f64().unwrap() > 0.0);
            assert!(g["matches_per_s"].as_f64().unwrap() > 0.0);
            assert_eq!(g["top1_outcome"], "matched");
        }
        assert!(json["parity"].is_null());

        assert!(parse_gallery_sizes("10,0").is_err());
        assert!(parse_gallery_sizes("ten").is_err());
        assert!(parse_gallery_sizes("1001").is_err());
        assert!(parse_gallery_sizes("").is_err());
        assert_eq!(parse_gallery_sizes("50, 10, 50").unwrap(), vec![50, 10]);
    }
}
